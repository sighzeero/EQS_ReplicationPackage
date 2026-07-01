"""
Esegue, per una o più tecnologie (docker / kubernetes / terraform),
seguendo il flusso:

pre-processing -> analisi -> training (baseline) -> selezione -> retraining

Nel dettaglio, per ciascuna tecnologia:
  1. Carica il dataset (data_loader.load_data)
  2. Rimuove le feature a varianza nulla
  3. Calcola matrice di correlazione, coppie altamente correlate e
     correlazione con il target (salvate in results/<tecnologia>/)
  4. Allena il modello baseline (tutte le feature) con valutazione
     walk-forward time-based -> metriche AUC/Accuracy
  5. Allena un RandomForest sullo split temporale e calcola la
     permutation importance sul test set
  6. Seleziona le feature finali integrando i ranking di correlazione
     con il target e permutation importance (nessuna soglia fissa)
  7. Bilancia (oversampling) SOLO il training set con le feature
     selezionate e allena il modello finale
  8. Rivaluta con lo stesso schema walk-forward time-based sul dataset
     ridotto e confronta con il modello baseline

Uso:
    python run_pipeline.py                     # esegue tutte le tecnologie
    python run_pipeline.py --technology docker  # esegue solo Docker
"""

import os
import sys
import json
import argparse

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from .pipeline import data_loader, feature_analysis, model_evaluation, rebalance_data

def run_for_technology(technology, dataset_type, verbose=True):
    paths = config.get_paths(technology, dataset_type)

    if verbose:
        print(
            f"\n{'=' * 70}\n"
            f"TECHNOLOGY: {technology.upper()}\n"
            f"DATASET: {dataset_type.upper()}\n"
            f"{'=' * 70}"
        )

    # -----------------------------------------------------------------
    # STEP 0 — LOAD DATA
    # -----------------------------------------------------------------
    X, y, releases = data_loader.load_data(paths["dataset"])

    total = len(y)
    class_dist = {
        "n_rows": int(total),
        "perc_failure_prone": float((y == 1).sum() / total * 100),
        "perc_non_failure_prone": float((y == 0).sum() / total * 100),
    }
    if verbose:
        print("\n=== FAILURE PRONE DISTRIBUTION ===")
        print(f"Class 1 (failure-prone): {class_dist['perc_failure_prone']:.2f}%")
        print(f"Class 0 (non failure-prone): {class_dist['perc_non_failure_prone']:.2f}%")

    # -----------------------------------------------------------------
    # STEP 1 — ZERO VARIANCE REMOVAL
    # -----------------------------------------------------------------
    X = X.loc[:, X.nunique() > 1]
    if verbose:
        print("\n=== AFTER ZERO VARIANCE REMOVAL ===")
        print("Remaining features:", X.shape[1])

    # -----------------------------------------------------------------
    # STEP 2 — CORRELATION ANALYSIS
    # -----------------------------------------------------------------
    feature_analysis.correlation_matrix(X, out_dir=paths["results_dir"])

    high_corr = feature_analysis.high_correlation_pairs(X, threshold=0.8)
    high_corr.to_csv(os.path.join(paths["results_dir"], "high_correlation_pairs.csv"), index=False)
    if verbose:
        print(f"\n=== HIGHLY CORRELATED FEATURES (>= 0.8): {len(high_corr)} pairs ===")

    corr_target = feature_analysis.correlation_with_target(X, y)
    corr_target.to_csv(os.path.join(paths["results_dir"], "correlation_with_target.csv"), index=False)

    # -----------------------------------------------------------------
    # STEP 3 — BASELINE MODEL (ALL FEATURES, WALK-FORWARD TIME-BASED)
    # -----------------------------------------------------------------
    if verbose:
        print("\n=== FULL MODEL (TIME-BASED) ===")
    auc_full, acc_full = model_evaluation.time_based_evaluation(X, y, releases, verbose=verbose)
    metrics_full = model_evaluation.summarize_metrics(auc_full, acc_full)

    # -----------------------------------------------------------------
    # STEP 4 — FEATURE IMPORTANCE (RF su split temporale, no rebalance)
    # -----------------------------------------------------------------
    X_train, X_test, y_train, y_test = feature_analysis.time_based_split(X, y, releases)

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    joblib.dump(rf, paths["model_full"], compress=3)

    sample_n = min(20000, len(X_test))
    sample_idx = X_test.sample(sample_n, random_state=config.RANDOM_STATE).index

    perm = permutation_importance(
        rf, X_test.loc[sample_idx], y_test.loc[sample_idx],
        n_repeats=3, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    perm_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": perm.importances_mean,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    perm_importance.to_csv(os.path.join(paths["results_dir"], "permutation_importance.csv"), index=False)

    # -----------------------------------------------------------------
    # STEP 5 — COMBINED FEATURE SELECTION (correlazione + importance)
    # -----------------------------------------------------------------
    selected_features, selection_summary = feature_analysis.select_features_combined(
        corr_target_df=corr_target,
        perm_importance_df=perm_importance,
        top_k=config.TOP_K,
    )
    selection_summary.to_csv(os.path.join(paths["results_dir"], "feature_selection_summary.csv"), index=False)

    with open(os.path.join(paths["results_dir"], "selected_features.json"), "w") as f:
        json.dump(selected_features, f, indent=2)
    joblib.dump(selected_features, paths["features_final"])

    if verbose:
        print(f"\n=== SELECTED FEATURES ({len(selected_features)}) ===")
        print(selected_features)

    # -----------------------------------------------------------------
    # STEP 6 — REBALANCE (SOLO TRAIN) + FINAL MODEL TRAINING
    # -----------------------------------------------------------------
    X_train_sel = X_train[selected_features]
    X_selected = X[selected_features]

    X_train_bal, y_train_bal = rebalance_data.rebalance_train(
        X_train_sel, y_train,
        target_ratio_1=config.REBALANCE_RATIO,
        random_state=config.RANDOM_STATE,
    )
    if verbose:
        print("\n=== TRAIN DISTRIBUTION AFTER REBALANCING ===")
        print(f"Class 1: {(y_train_bal == 1).mean() * 100:.2f}%")
        print(f"Class 0: {(y_train_bal == 0).mean() * 100:.2f}%")

    final_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    final_model.fit(X_train_bal, y_train_bal)
    joblib.dump(final_model, paths["model_final"], compress=3)

    # -----------------------------------------------------------------
    # STEP 7 — FINAL EVALUATION (WALK-FORWARD TIME-BASED, SELECTED FEATURES)
    # -----------------------------------------------------------------
    if verbose:
        print("\n=== FINAL MODEL (SELECTED FEATURES, TIME-BASED) ===")
    auc_final, acc_final = model_evaluation.time_based_evaluation(X_selected, y, releases, verbose=verbose)
    metrics_final = model_evaluation.summarize_metrics(auc_final, acc_final)

    # -----------------------------------------------------------------
    # STEP 8 — SALVATAGGIO CONFRONTO FULL vs FINAL
    # -----------------------------------------------------------------
    comparison = pd.DataFrame([
        {"model": "full", "n_features": int(X.shape[1]), **metrics_full},
        {"model": "final_selected", "n_features": len(selected_features), **metrics_final},
    ])
    comparison.to_csv(os.path.join(paths["results_dir"], "model_comparison.csv"), index=False)

    with open(os.path.join(paths["results_dir"], "class_distribution.json"), "w") as f:
        json.dump(class_dist, f, indent=2)

    final_summary = corr_target.merge(perm_importance, on="feature") \
        .merge(selection_summary[["feature", "combined_rank"]], on="feature", how="left") \
        .sort_values("importance", ascending=False)
    final_summary.to_csv(os.path.join(paths["results_dir"], "final_feature_analysis.csv"), index=False)

    if verbose:
        print("\n=== MODEL COMPARISON (FULL vs FINAL) ===")
        print(comparison)

    return {
        "technology": technology,
        "dataset": dataset_type,
        "metrics_full": metrics_full,
        "metrics_final": metrics_final,
        "selected_features": selected_features,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Esegue la pipeline di feature selection e training per una o più tecnologie."
    )
    parser.add_argument(
        "--technology", "-t",
        choices=config.TECHNOLOGIES + ["all"],
        default="all",
        help="Tecnologia da elaborare (docker/kubernetes/terraform) oppure 'all' per eseguirle tutte.",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        choices=config.DATASET_TYPES,
        default="composite",
        help="Tipo di dataset: raw oppure composite.",
    )
    args = parser.parse_args()

    technologies = config.TECHNOLOGIES if args.technology == "all" else [args.technology]

    all_results = []
    for tech in technologies:
        result = run_for_technology(
            tech,
            args.dataset
        )
        all_results.append(result)

    print("\n\n" + "=" * 70)
    print("RIEPILOGO FINALE — TUTTE LE TECNOLOGIE")
    print("=" * 70)
    for r in all_results:
        print(f"\n{r['technology'].upper()} ({args.dataset})")
        print(f"  Full  -> AUC: {r['metrics_full']['mean_auc']:.4f} | Acc: {r['metrics_full']['mean_accuracy']:.4f}")
        print(f"  Final -> AUC: {r['metrics_final']['mean_auc']:.4f} | Acc: {r['metrics_final']['mean_accuracy']:.4f}")
        print(f"  Selected features ({len(r['selected_features'])}): {r['selected_features']}")


if __name__ == "__main__":
    main()