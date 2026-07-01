import pandas as pd
from sklearn.utils import resample


def rebalance_train(X_train, y_train, target_ratio_1=0.55, random_state=42):
    """
    Esegue l'oversampling della classe minoritaria sul solo training set,
    fino a raggiungere la proporzione target_ratio_1 di istanze failure-prone.

    Se la classe 1 è già >= target_ratio_1 nel training set, i dati vengono
    restituiti invariati.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series (0/1)
    target_ratio_1 : float
        Proporzione desiderata della classe 1 nel training set risultante.
    random_state : int

    Returns
    -------
    X_bal, y_bal : training set bilanciato (indici resettati, righe mescolate)
    """
    df = X_train.copy()
    df["_target"] = y_train.values

    df_majority = df[df["_target"] == 0]
    df_minority = df[df["_target"] == 1]

    n_majority = len(df_majority)
    n_minority = len(df_minority)

    if n_majority == 0 or n_minority == 0:
        X_bal = df.drop(columns=["_target"]).reset_index(drop=True)
        y_bal = df["_target"].reset_index(drop=True)
        return X_bal, y_bal

    current_ratio_1 = n_minority / (n_majority + n_minority)
    if current_ratio_1 >= target_ratio_1:
        X_bal = df.drop(columns=["_target"]).reset_index(drop=True)
        y_bal = df["_target"].reset_index(drop=True)
        return X_bal, y_bal

    n_minority_target = int(round((target_ratio_1 * n_majority) / (1 - target_ratio_1)))

    df_minority_upsampled = resample(
        df_minority,
        replace=True,
        n_samples=n_minority_target,
        random_state=random_state,
    )

    df_balanced = pd.concat([df_majority, df_minority_upsampled])
    df_balanced = df_balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)

    X_bal = df_balanced.drop(columns=["_target"])
    y_bal = df_balanced["_target"]

    return X_bal, y_bal