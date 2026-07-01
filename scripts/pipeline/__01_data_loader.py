import pandas as pd

NON_FEATURE_COLUMNS = ["failure_prone", "commit", "committed_at", "filepath", "repo_id"]


def load_data(path, sort_by="committed_at", target_col="failure_prone", id_col="commit"):
    """
    Carica il CSV e restituisce (X, y, releases).

    Parameters
    ----------
    path : str
        Path del dataset CSV.
    sort_by : str
        Colonna usata per ordinare cronologicamente le righe.
    target_col : str
        Nome della colonna target binaria.
    id_col : str
        Colonna usata come "release"/commit per lo split temporale.

    Returns
    -------
    X : pd.DataFrame       — feature predittive
    y : pd.Series          — target binario (failure_prone)
    releases : pd.Series   — chiave di ordinamento/release per lo split temporale
    """
    df = pd.read_csv(path).fillna(0)

    if sort_by in df.columns:
        df = df.sort_values(by=[sort_by]).reset_index(drop=True)
    else:
        print(f"[WARN] Colonna '{sort_by}' non trovata: dataset mantenuto nell'ordine originale.")

    if target_col not in df.columns:
        raise KeyError(f"Colonna target '{target_col}' non trovata nel dataset: {path}")

    cols_to_drop = [c for c in NON_FEATURE_COLUMNS if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df[target_col]
    releases = df[id_col] if id_col in df.columns else df.index.to_series()

    return X, y, releases