"""
inference.py
Load saved model and predict house prices on new input data.
"""

import numpy as np
import pandas as pd
import joblib
import os


def load_artifacts(model_dir: str = "models/"):
    model         = joblib.load(os.path.join(model_dir, "house_price_model.pkl"))
    scaler        = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
    print(f"[INFO] Artifacts loaded from {model_dir}")
    return model, scaler, feature_names


def predict_price(input_dict: dict, model, scaler, feature_names: list) -> dict:
    """
    Predict sale price from a dictionary of feature values.
    Missing features are filled with 0.
    Returns predicted price and confidence interval estimate.
    """
    row = pd.DataFrame([{f: input_dict.get(f, 0) for f in feature_names}])
    row_scaled = scaler.transform(row)

    log_pred = model.predict(row_scaled)[0]
    price    = np.expm1(log_pred)

    # Rough confidence interval (±10% as heuristic for display)
    return {
        "predicted_price": round(float(price), 2),
        "price_low":       round(float(price * 0.90), 2),
        "price_high":      round(float(price * 1.10), 2),
        "log_prediction":  round(float(log_pred), 5),
    }


def predict_batch(df: pd.DataFrame, model, scaler, feature_names: list) -> pd.DataFrame:
    """Predict prices for a dataframe of houses."""
    # Align columns
    X = pd.DataFrame(index=df.index)
    for f in feature_names:
        X[f] = df[f] if f in df.columns else 0

    X_scaled  = scaler.transform(X)
    log_preds = model.predict(X_scaled)
    prices    = np.expm1(log_preds)

    df = df.copy()
    df["PredictedPrice"] = prices.round(2)
    return df
