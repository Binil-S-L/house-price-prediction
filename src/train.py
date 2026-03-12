"""
train.py
Model training, benchmarking, evaluation, and saving for House Price Prediction.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── Models ────────────────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "Ridge":            Ridge(alpha=10),
        "Lasso":            Lasso(alpha=0.001, max_iter=5000),
        "Random Forest":    RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                       max_depth=4, random_state=42),
        "XGBoost":          XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                         subsample=0.8, colsample_bytree=0.8,
                                         random_state=42, verbosity=0),
        "CatBoost":         CatBoostRegressor(iterations=300, learning_rate=0.05,
                                              depth=6, random_seed=42, verbose=0),
        "LightGBM":         LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                          max_depth=5, random_state=42, verbose=-1),
    }


# ── Train & Evaluate ──────────────────────────────────────────────────────────
def train_and_evaluate(models: dict, X_train, X_test, y_train, y_test) -> tuple:
    results = []

    for name, model in models.items():
        print(f"\n[TRAIN] {name}...")
        model.fit(X_train, y_train)

        y_pred_log = model.predict(X_test)

        # Inverse log-transform for interpretable metrics
        y_pred_actual = np.expm1(y_pred_log)
        y_test_actual = np.expm1(y_test)

        mae  = mean_absolute_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        r2   = r2_score(y_test_actual, y_pred_actual)

        # RMSLE (on log scale — lower is better)
        rmsle = np.sqrt(mean_squared_error(y_test, y_pred_log))

        results.append({
            "Model":  name,
            "MAE":    round(mae,   2),
            "RMSE":   round(rmse,  2),
            "R²":     round(r2,    4),
            "RMSLE":  round(rmsle, 5),
        })
        print(f"  MAE: ${mae:,.0f}  |  RMSE: ${rmse:,.0f}  |  R²: {r2:.4f}  |  RMSLE: {rmsle:.5f}")

    df_results = pd.DataFrame(results).sort_values("R²", ascending=False).reset_index(drop=True)
    print("\n[BENCHMARK RESULTS]\n", df_results.to_string(index=False))
    return df_results, models


def get_best_model(models: dict, results_df: pd.DataFrame):
    best_name = results_df.iloc[0]["Model"]
    print(f"\n[INFO] Best model: {best_name} (R²={results_df.iloc[0]['R²']})")
    return best_name, models[best_name]


# ── Save ─────────────────────────────────────────────────────────────────────
def save_artifacts(model, scaler, feature_names, path: str = "models/"):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model,         os.path.join(path, "house_price_model.pkl"))
    joblib.dump(scaler,        os.path.join(path, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(path, "feature_names.pkl"))
    print(f"[INFO] Artifacts saved to {path}")


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_model_comparison(results_df: pd.DataFrame, save_path: str = "app/assets/model_comparison.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric, color in zip(axes, ["R²", "RMSE", "MAE"], ["#1F5C99", "#C9A84C", "#4CAF50"]):
        sorted_df = results_df.sort_values(metric, ascending=(metric != "R²"))
        ax.barh(sorted_df["Model"], sorted_df[metric], color=color, alpha=0.85)
        ax.set_title(f"Model Comparison — {metric}", fontweight="bold")
        ax.set_xlabel(metric)
        for i, (val, model) in enumerate(zip(sorted_df[metric], sorted_df["Model"])):
            ax.text(val * 0.02 if metric == "R²" else val + val * 0.01, i,
                    f"{val:.4f}" if metric == "R²" else f"${val:,.0f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Model comparison saved → {save_path}")


def plot_predictions(model, X_test, y_test, save_path: str = "app/assets/predictions.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    y_pred = np.expm1(model.predict(X_test))
    y_true = np.expm1(y_test)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.4, color="#1F5C99", s=20)
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect prediction")
    axes[0].set_xlabel("Actual Price ($)")
    axes[0].set_ylabel("Predicted Price ($)")
    axes[0].set_title("Actual vs Predicted Prices")
    axes[0].legend()

    # Residuals
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=50, color="#C9A84C", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Predictions plot saved → {save_path}")


def plot_feature_importance(model, feature_names: list, top_n: int = 15,
                             save_path: str = "app/assets/feature_importance.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if not hasattr(model, "feature_importances_"):
        print("[WARN] Model does not support feature importances.")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]
    top_feat    = [feature_names[i] for i in indices]
    top_vals    = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_feat[::-1], top_vals[::-1], color="#1F5C99", alpha=0.85)
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Feature importance saved → {save_path}")


def plot_price_distribution(y_train, save_path: str = "app/assets/price_distribution.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    prices = np.expm1(y_train)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(prices, bins=60, color="#1F5C99", edgecolor="white", alpha=0.85)
    axes[0].set_title("Sale Price Distribution (original)")
    axes[0].set_xlabel("Sale Price ($)")

    axes[1].hist(np.log1p(prices), bins=60, color="#C9A84C", edgecolor="white", alpha=0.85)
    axes[1].set_title("Log-transformed Sale Price")
    axes[1].set_xlabel("log(Sale Price)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Price distribution saved → {save_path}")
