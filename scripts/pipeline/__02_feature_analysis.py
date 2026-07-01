import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from statsmodels.stats.outliers_influence import variance_inflation_factor


def correlation_matrix(X, out_dir=None, prefix=""):
    """Calcola la matrice di correlazione di Pearson + heatmap."""
    corr = X.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Matrix")
    plt.tight_layout()

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        corr.to_csv(os.path.join(out_dir, f"{prefix}correlation_matrix.csv"))
        plt.savefig(os.path.join(out_dir, f"{prefix}correlation_matrix.png"), dpi=150)

    plt.close()
    return corr


def high_correlation_pairs(X, threshold=0.8):
    """Restituisce le coppie di feature con |corr| >= threshold."""
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    pairs = [
        (row, col, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= threshold
    ]
    pairs = sorted(pairs, key=lambda x: -x[2])
    return pd.DataFrame(pairs, columns=["feature_1", "feature_2", "abs_correlation"])


def correlation_with_target(X, y):
    """Correlazione di Pearson assoluta tra ogni feature e il target binario."""
    rows = []
    for col in X.columns:
        value = abs(np.corrcoef(X[col], y)[0, 1])
        rows.append((col, value))

    corr_df = pd.DataFrame(rows, columns=["feature", "target_corr"])
    return corr_df.sort_values("target_corr", ascending=False).reset_index(drop=True)


def compute_vif(X):
    vif = pd.DataFrame()
    vif["feature"] = X.columns
    vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif.sort_values("VIF", ascending=False)


def reduce_by_vif(X, threshold=10, verbose=True):
    """Rimuove iterativamente la feature con VIF più alto finché tutte sono sotto threshold."""
    X_copy = X.copy()

    while X_copy.shape[1] > 1:
        vif = compute_vif(X_copy)
        max_vif = vif["VIF"].max()

        if max_vif < threshold:
            break

        feature_to_remove = vif.iloc[0]["feature"]
        if verbose:
            print(f"Removing (VIF={max_vif:.2f}): {feature_to_remove}")
        X_copy = X_copy.drop(columns=[feature_to_remove])

    return X_copy


def time_based_split(X, y, releases, test_size=0.3):
    """
    Split cronologico: l'ultima frazione `test_size` delle righe viene usata come test set.
    """
    n = len(X)
    split_index = int(n * (1 - test_size))

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


def select_features_by_importance(X, y, releases, top_k=20, n_repeats=10, random_state=42):
    """
    Allena un RandomForest su uno split temporale e ordina le feature
    per permutation importance calcolata sul test set held-out.
    """
    X_train, X_test, y_train, y_test = time_based_split(X, y, releases)

    model = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)

    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    selected_features = importance_df.head(top_k)["feature"].tolist()

    return X[selected_features], importance_df


def select_features_combined(corr_target_df, perm_importance_df, top_k=25):
    """
    Selezione combinata delle feature:
    non usa una soglia fissa, ma integra i ranking derivati da due criteri
    indipendenti:
      - potere predittivo lineare (correlazione assoluta con il target)
      - contributo effettivo alle prestazioni del modello (permutation
        importance)

    Ogni feature riceve un rank in ciascuna classifica (1 = migliore).
    Il rank combinato è la somma dei due rank: le feature che sono ben
    posizionate in ENTRAMBE le classifiche emergono in cima, privilegiando
    così le variabili rilevanti sotto entrambi i punti di vista.

    Parameters
    ----------
    corr_target_df : DataFrame con colonne ["feature", "target_corr"]
    perm_importance_df : DataFrame con colonne ["feature", "importance"]
    top_k : numero di feature finali da selezionare

    Returns
    -------
    selected_features : list[str]
    summary : DataFrame con i rank e il rank combinato, ordinato per
        combined_rank crescente.
    """
    corr_ranked = corr_target_df.copy()
    corr_ranked["rank_corr"] = corr_ranked["target_corr"].rank(ascending=False, method="min")

    perm_ranked = perm_importance_df.copy()
    perm_ranked["rank_perm"] = perm_ranked["importance"].rank(ascending=False, method="min")

    summary = corr_ranked.merge(perm_ranked, on="feature", how="inner")
    summary["combined_rank"] = summary["rank_corr"] + summary["rank_perm"]
    summary = summary.sort_values("combined_rank", ascending=True).reset_index(drop=True)

    selected_features = summary.head(top_k)["feature"].tolist()

    return selected_features, summary