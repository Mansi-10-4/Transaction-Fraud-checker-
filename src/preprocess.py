import os
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
   
    if not os.path.exists(path):
        logger.warning("Dataset not found at %s — generating synthetic data.", path)
        return _generate_fallback_data()

    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns", *df.shape)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic data-quality checks and cleaning:
    - Drop fully-duplicate rows
    - Fill numeric missing values with column medians
    - Log summary stats
    """
    original_len = len(df)

    # Drop duplicates
    df = df.drop_duplicates()
    if len(df) < original_len:
        logger.info("Dropped %d duplicate rows", original_len - len(df))

    # Handle missing values
    missing = df.isnull().sum()
    if missing.any():
        logger.info("Missing values detected:\n%s", missing[missing > 0])
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
        logger.info("Filled missing values with column medians.")
    else:
        logger.info("No missing values found.")

    # Log class distribution
    if "Class" in df.columns:
        fraud_pct = df["Class"].mean() * 100
        logger.info(
            "Class distribution — Legitimate: %d  |  Fraud: %d  (%.4f%% fraud)",
            (df["Class"] == 0).sum(),
            (df["Class"] == 1).sum(),
            fraud_pct,
        )

    return df


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "Class",
    drop_cols: list = None,
):
    
    drop_cols = drop_cols or []
    # Always drop these if present
    always_drop = ["user_id", "Unnamed: 0"]
    cols_to_drop = list(set(always_drop + drop_cols + [target_col]))
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]

    X = df.drop(columns=cols_to_drop)
    y = df[target_col]
    logger.info("Feature matrix: %s  |  Target: %s", X.shape, y.shape)
    return X, y


def train_test_stratified_split(X, y, test_size: float = TEST_SIZE):
    """
    Stratified train/test split that preserves fraud class ratio.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(
        "Split — Train: %d (fraud=%d)  |  Test: %d (fraud=%d)",
        len(X_train), y_train.sum(),
        len(X_test), y_test.sum(),
    )
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, sampling_strategy: float = 0.1):
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance
    the training set.

    sampling_strategy=0.1 means the minority class will be upsampled to
    10% of the majority class size — a reasonable starting point.
    """
    logger.info(
        "Applying SMOTE (strategy=%.2f) — before: %s fraud out of %d samples",
        sampling_strategy, y_train.sum(), len(y_train),
    )
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(
        "After SMOTE: %d fraud out of %d samples (%.2f%%)",
        y_res.sum(), len(y_res), y_res.mean() * 100,
    )
    return X_res, y_res


def get_scaler() -> StandardScaler:
    """Return a fresh StandardScaler (fitted inside a pipeline)."""
    return StandardScaler()



def preprocess_pipeline(path: str = DATA_PATH):
    """
    End-to-end convenience function used by train.py.

    Returns
    -------
    X_train_res : array  — SMOTE-balanced training features
    X_test      : array  — held-out test features
    y_train_res : array  — SMOTE-balanced training labels
    y_test      : array  — held-out test labels
    feature_names : list — names of feature columns
    """
    df = load_data(path)
    df = clean_data(df)
    X, y = split_features_target(df)
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_stratified_split(X, y)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Balance training set with SMOTE
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train)

    return X_train_res, X_test_scaled, y_train_res, y_test, feature_names, scaler


def _generate_fallback_data(n_samples: int = 10_000) -> pd.DataFrame:
    """Generate a minimal synthetic dataset when no CSV is available."""
    np.random.seed(RANDOM_STATE)
    n_fraud = int(n_samples * 0.002)
    n_legit = n_samples - n_fraud

    cols = [f"V{i}" for i in range(1, 29)]

    legit = np.random.randn(n_legit, 28)
    fraud = np.random.randn(n_fraud, 28)
    fraud[:, [0, 2, 9, 10, 13]] -= 3

    features = np.vstack([legit, fraud])
    df = pd.DataFrame(features, columns=cols)
    df["Time"] = np.random.uniform(0, 172800, n_samples)
    df["Amount"] = np.abs(np.random.lognormal(3.5, 1.5, n_samples))
    df["Class"] = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)]).astype(int)
    df["user_id"] = np.random.randint(0, 1000, n_samples)

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    df.to_csv(out_path, index=False)
    logger.info("Synthetic dataset saved to %s", out_path)
    return df
