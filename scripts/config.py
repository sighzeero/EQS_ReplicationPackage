import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASETS = {
    "raw": {
        "docker": os.path.join(DATA_DIR, "docker", "docker_dataset_raw.csv"),
        "kubernetes": os.path.join(DATA_DIR, "kubernetes", "kubernetes_dataset_raw.csv"),
        "terraform": os.path.join(DATA_DIR, "terraform", "terraform_dataset_raw.csv"),
    },

    "composite": {
        "docker": os.path.join(DATA_DIR, "docker", "docker_dataset_cross_cpx.csv"),
        "kubernetes": os.path.join(DATA_DIR, "kubernetes", "kubernetes_dataset_cross_cpx.csv"),
        "terraform": os.path.join(DATA_DIR, "terraform", "terraform_dataset_cross_cpx.csv"),
    },
}

DATASET_TYPES = list(DATASETS.keys())
TECHNOLOGIES = list(DATASETS["raw"].keys())

TOP_K = 25                 # numero di feature selezionate dalla permutation importance
REBALANCE_RATIO = 0.55     # proporzione target della classe 1 nel solo train set
RANDOM_STATE = 42


def get_paths(technology, dataset_type):
    technology = technology.lower()
    dataset_type = dataset_type.lower()

    if dataset_type not in DATASETS:
        raise ValueError(
            f"Dataset '{dataset_type}' non supportato."
        )

    if technology not in DATASETS[dataset_type]:
        raise ValueError(
            f"Tecnologia '{technology}' non supportata."
        )

    return {
        "dataset": DATASETS[dataset_type][technology],

        "model_full": os.path.join(
            MODELS_DIR,
            f"rf_model_full_{technology}_{dataset_type}.joblib"
        ),

        "model_final": os.path.join(
            MODELS_DIR,
            f"rf_model_final_{technology}_{dataset_type}.joblib"
        ),

        "features_final": os.path.join(
            MODELS_DIR,
            f"rf_feature_names_{technology}_{dataset_type}.joblib"
        ),

        "results_dir": os.path.join(
            RESULTS_DIR,
            dataset_type,
            technology
        ),
    }