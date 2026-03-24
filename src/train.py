import os
import sys
import json
import logging
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# --- path fix so we can run from project root ---
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import preprocess_pipeline, load_data, clean_data, split_features_target
from feature_engineering import engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            C=0.1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=100,   # handles imbalance
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Compute key metrics for an already-fitted model."""
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = model.predict(X_test).astype(float)

    y_pred = model.predict(X_test)

    # IsolationForest returns -1 (anomaly) / 1 (normal); remap to 1/0
    if isinstance(model, IsolationForest):
        y_pred = (y_pred == -1).astype(int)
        y_prob = -model.score_samples(X_test)   # higher = more anomalous

    metrics = {
        "model": name,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    logger.info(
        "[%s]  Precision=%.4f  Recall=%.4f  F1=%.4f  AUC=%.4f",
        name, metrics["precision"], metrics["recall"],
        metrics["f1"], metrics["roc_auc"],
    )
    return metrics


def train_and_evaluate():
    logger.info("=" * 60)
    logger.info("FRAUD DETECTION — MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Load and preprocess
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
    df = load_data(data_path)
    df = clean_data(df)

    # 2. Feature engineering (fast mode; no per-row window scan)
    df_fe = engineer_features(df.copy(), fast_mode=True)

    # 3. Split features / target
    X, y = split_features_target(df_fe)
    feature_names = list(X.columns)

    # 4. Stratified split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # 5. Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # 6. SMOTE on training data
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(sampling_strategy=0.15, random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
    logger.info("SMOTE complete: %d samples (%d fraud)", len(y_train_res), y_train_res.sum())

    # 7. Train supervised models
    models = get_models()
    results = []

    for name, model in models.items():
        logger.info("Training %s …", name)
        model.fit(X_train_res, y_train_res)
        metrics = evaluate_model(name, model, X_test_sc, y_test)
        results.append(metrics)

    # 8. Isolation Forest (unsupervised — trained on full training set)
    logger.info("Training Isolation Forest …")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=RANDOM_STATE,
    )
    iso.fit(X_train_sc)
    iso_metrics = evaluate_model("Isolation Forest", iso, X_test_sc, y_test)
    results.append(iso_metrics)

    # 9. Compare and pick best supervised model by ROC-AUC
    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(results_df[["model", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))

    # Best supervised model (exclude IsolationForest from auto-select)
    supervised_results = [r for r in results if r["model"] != "Isolation Forest"]
    best_result = max(supervised_results, key=lambda r: r["roc_auc"])
    best_name = best_result["model"]
    best_model = models[best_name]

    logger.info("Best model: %s (AUC=%.4f)", best_name, best_result["roc_auc"])

    # Detailed classification report for best model
    y_pred = best_model.predict(X_test_sc)
    print(f"\nClassification Report — {best_name}:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    # 10. Persist artifacts
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # Save all trained models for ensemble / fallback
    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODELS_DIR, f"{safe_name}.pkl"))
    joblib.dump(iso, os.path.join(MODELS_DIR, "isolation_forest.pkl"))

    # Save metadata
    metadata = {
        "best_model": best_name,
        "feature_names": feature_names,
        "metrics": results,
        "smote_sampling_strategy": 0.15,
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("All artifacts saved to %s/", MODELS_DIR)
    return best_model, scaler, feature_names, results_df


if __name__ == "__main__":
    train_and_evaluate()
