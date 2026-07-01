import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, accuracy_score


def time_based_evaluation(X, y, releases, verbose=True):
    """
    Valutazione walk-forward: per ogni release i, allena su tutte le
    release [0..i] e testa sulla release i+1. Restituisce le liste di
    AUC e accuracy per ogni release testata.
    """
    unique_releases = sorted(releases.unique())

    aucs = []
    accuracies = []

    for i in range(len(unique_releases) - 1):
        train_releases = unique_releases[:i + 1]
        test_release = unique_releases[i + 1]

        train_idx = releases.isin(train_releases)
        test_idx = releases == test_release

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if len(np.unique(y_train)) < 2:
            if verbose:
                print(f"[skip] iterazione {i}: una sola classe nel training set")
            continue

        model = Pipeline([
            ("scaler", MinMaxScaler()),
            ("clf", DecisionTreeClassifier(random_state=42)),
        ])
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)
        if proba.shape[1] < 2:
            if verbose:
                print(f"[skip] iterazione {i}: predizione a classe singola")
            continue

        preds_proba = proba[:, 1]
        preds_class = model.predict(X_test)

        if len(np.unique(y_test)) > 1:
            aucs.append(roc_auc_score(y_test, preds_proba))
        accuracies.append(accuracy_score(y_test, preds_class))

    if verbose:
        print("Mean AUC:", np.mean(aucs) if aucs else float("nan"))
        print("Std AUC:", np.std(aucs) if aucs else float("nan"))
        print("Mean Accuracy:", np.mean(accuracies) if accuracies else float("nan"))
        print("Std Accuracy:", np.std(accuracies) if accuracies else float("nan"))

    return aucs, accuracies


def feature_importance_tree(X, y):
    """Allena un singolo DecisionTree su tutti i dati e restituisce le Gini importance."""
    model = Pipeline([
        ("scaler", MinMaxScaler()),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    model.fit(X, y)

    tree = model.named_steps["clf"]
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": tree.feature_importances_,
    })
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def summarize_metrics(aucs, accuracies):
    """Riassunto compatto usato per salvare/confrontare i risultati tra gli step."""
    return {
        "mean_auc": float(np.mean(aucs)) if len(aucs) else float("nan"),
        "std_auc": float(np.std(aucs)) if len(aucs) else float("nan"),
        "mean_accuracy": float(np.mean(accuracies)) if len(accuracies) else float("nan"),
        "std_accuracy": float(np.std(accuracies)) if len(accuracies) else float("nan"),
        "n_releases_evaluated": len(accuracies),
    }