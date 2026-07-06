"""
Train Demand Forecasting Models
Author: Jeffrey Appiagyei | GitHub: boakyejeff
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)


def create_lag_features(df: pd.DataFrame, lags: list[int] = None) -> pd.DataFrame:
    """Create lag features for time series forecasting."""
    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28]
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("product_id")["demand"].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, windows: list[int] = None) -> pd.DataFrame:
    """Create rolling window statistics."""
    if windows is None:
        windows = [7, 14, 28]
    df = df.copy()
    for window in windows:
        rolled = df.groupby("product_id")["demand"].shift(1).rolling(window)
        df[f"rolling_mean_{window}"] = rolled.mean().values
        df[f"rolling_std_{window}"] = rolled.std().values
        df[f"rolling_min_{window}"] = rolled.min().values
        df[f"rolling_max_{window}"] = rolled.max().values
    return df


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar-based features."""
    df = df.copy()
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_year"] = pd.to_datetime(df["date"]).dt.dayofyear
    df["week_of_year"] = pd.to_datetime(df["date"]).dt.isocalendar().week.astype(int)
    df["quarter"] = pd.to_datetime(df["date"]).dt.quarter
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering pipeline."""
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_calendar_features(df)
    df = df.dropna()
    return df


def train_lightgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM model."""
    model = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[],
    )
    return model


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost model."""
    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_prophet(df: pd.DataFrame, product_id: str):
    """Train Prophet model for a single product."""
    from prophet import Prophet

    prod_df = df[df["product_id"] == product_id][["date", "demand"]].copy()
    prod_df.columns = ["ds", "y"]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model.fit(prod_df)
    return model


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_DIR / "demand.csv", parse_dates=["date"])

    print("Engineering features...")
    df_feat = engineer_features(df)

    feature_cols = [
        "price", "promotion", "is_holiday",
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_28",
        "rolling_mean_7", "rolling_std_7", "rolling_min_7", "rolling_max_7",
        "rolling_mean_14", "rolling_std_14", "rolling_min_14", "rolling_max_14",
        "rolling_mean_28", "rolling_std_28", "rolling_min_28", "rolling_max_28",
        "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos",
        "day_of_year", "week_of_year", "quarter",
    ]

    X = df_feat[feature_cols]
    y = df_feat["demand"]

    split_idx = int(len(df_feat) * 0.8)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training set: {len(X_train):,} rows")
    print(f"Validation set: {len(X_val):,} rows")

    print("\nTraining LightGBM...")
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
    joblib.dump(lgb_model, MODEL_DIR / "lgb_model.joblib")
    print("LightGBM saved.")

    print("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    joblib.dump(xgb_model, MODEL_DIR / "xgb_model.joblib")
    print("XGBoost saved.")

    print("Training Prophet (sample product)...")
    sample_product = df["product_id"].unique()[0]
    prophet_model = train_prophet(df, sample_product)
    joblib.dump(prophet_model, MODEL_DIR / "prophet_model.joblib")
    print("Prophet saved.")

    joblib.dump(feature_cols, MODEL_DIR / "feature_cols.joblib")
    joblib.dump(df_feat, MODEL_DIR / "processed_data.joblib")

    print("\nAll models saved to models/")


if __name__ == "__main__":
    main()
