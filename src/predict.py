import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import engineer_features

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


_cache = {}   # module-level cache so model is only loaded once


def load_artifacts(models_dir: str = MODELS_DIR):
    """
    Load the best model, scaler, and feature names from disk.
    Results are cached after the first call.
    """
    if _cache:
        return _cache["model"], _cache["scaler"], _cache["feature_names"]

    model_path    = os.path.join(models_dir, "best_model.pkl")
    scaler_path   = os.path.join(models_dir, "scaler.pkl")
    meta_path     = os.path.join(models_dir, "metadata.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run `python src/train.py` first to train and save the model."
        )

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    with open(meta_path) as f:
        meta = json.load(f)
    feature_names = meta["feature_names"]

    _cache["model"]         = model
    _cache["scaler"]        = scaler
    _cache["feature_names"] = feature_names

    logger.info("Loaded model: %s | features: %d", meta.get("best_model"), len(feature_names))
    return model, scaler, feature_names


def build_inference_df(transaction: dict, feature_names: list) -> pd.DataFrame:
    """
    Convert a raw transaction dict to a DataFrame with correct column order.
    Missing features are filled with 0 (safe default for scaled PCA features).
    """
    row = {col: transaction.get(col, 0.0) for col in feature_names}
    return pd.DataFrame([row])


def predict_single(transaction: dict) -> dict:
    
    model, scaler, feature_names = load_artifacts()
    df = build_inference_df(transaction, feature_names)
    X = scaler.transform(df)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X)[0, 1])
    else:
        prob = float(model.decision_function(X)[0])
        # Clamp to [0, 1] range for anomaly detectors
        prob = max(0.0, min(1.0, (prob + 1) / 2))

    label = "fraud" if prob >= 0.5 else "legitimate"
    return {"label": label, "probability": round(prob, 6), "fraud": prob >= 0.5}


def predict_batch(transactions: list) -> list:
    """
    Predict fraud for a batch of transaction dicts.
    Returns a list of prediction dicts.
    """
    model, scaler, feature_names = load_artifacts()
    rows = [build_inference_df(t, feature_names).iloc[0] for t in transactions]
    df = pd.DataFrame(rows)
    X = scaler.transform(df)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        raw = model.decision_function(X)
        probs = np.clip((raw + 1) / 2, 0, 1)

    results = []
    for prob in probs:
        prob = float(prob)
        results.append({
            "label": "fraud" if prob >= 0.5 else "legitimate",
            "probability": round(prob, 6),
            "fraud": prob >= 0.5,
        })
    return results


if __name__ == "__main__":
    # Simulate a test transaction
    sample = {f"V{i}": float(np.random.randn()) for i in range(1, 29)}
    sample["Time"] = 50000.0
    sample["Amount"] = 120.0

    result = predict_single(sample)
    print("Prediction:", result)
