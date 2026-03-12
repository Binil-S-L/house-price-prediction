"""
preprocess.py
Data loading, cleaning, and feature engineering for House Price Prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings("ignore")


# ── Load ──────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ── Clean ─────────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame, target: str = "SalePrice") -> pd.DataFrame:
    df = df.copy()

    # Drop ID column if present
    if "Id" in df.columns:
        df.drop(columns=["Id"], inplace=True)

    # Drop columns with >40% missing values
    threshold = 0.4 * len(df)
    df = df[df.columns[df.isnull().sum() < threshold]]

    # Fill numeric NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in num_cols:
        num_cols.remove(target)
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill categorical NaN with mode
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

    print(f"[INFO] After cleaning: {df.shape[1]} columns, {df.isnull().sum().sum()} nulls remaining")
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Age of house at sale
    if "YearBuilt" in df.columns and "YrSold" in df.columns:
        df["HouseAge"]     = df["YrSold"] - df["YearBuilt"]
        df["RemodelAge"]   = df["YrSold"] - df.get("YearRemodAdd", df["YearBuilt"])

    # Total square footage
    if all(c in df.columns for c in ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]):
        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

    # Total bathrooms
    bath_cols = ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"]
    if all(c in df.columns for c in bath_cols):
        df["TotalBaths"] = (df["FullBath"] + 0.5 * df["HalfBath"] +
                            df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])

    # Porch area
    porch_cols = ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
    available  = [c for c in porch_cols if c in df.columns]
    if available:
        df["TotalPorchSF"] = df[available].sum(axis=1)

    # Has pool / garage / basement
    if "PoolArea"  in df.columns: df["HasPool"]     = (df["PoolArea"]   > 0).astype(int)
    if "GarageArea"in df.columns: df["HasGarage"]   = (df["GarageArea"] > 0).astype(int)
    if "TotalBsmtSF"in df.columns:df["HasBasement"] = (df["TotalBsmtSF"]> 0).astype(int)

    print(f"[INFO] After feature engineering: {df.shape[1]} columns")
    return df


# ── Encode ────────────────────────────────────────────────────────────────────
def encode_features(df: pd.DataFrame, target: str = "SalePrice") -> pd.DataFrame:
    df = df.copy()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # One-hot encode categoricals (drop first to avoid multicollinearity)
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print(f"[INFO] After encoding: {df.shape[1]} features")
    return df


# ── Split & Scale ─────────────────────────────────────────────────────────────
def split_and_scale(df: pd.DataFrame, target: str = "SalePrice",
                    test_size: float = 0.2, random_state: int = 42):
    """
    Log-transform target (reduces skew), split, scale.
    Returns X_train, X_test, y_train, y_test, feature_names, scaler, target_mean, target_std
    """
    X = df.drop(columns=[target])
    y = np.log1p(df[target])   # log-transform to normalise price distribution

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f"[INFO] Train: {X_train_s.shape} | Test: {X_test_s.shape}")
    return X_train_s, X_test_s, y_train, y_test, feature_names, scaler
