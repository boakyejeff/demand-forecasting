"""
Evaluate Forecasting Models
Author: Jeffrey Appiagyei | GitHub: boakyejeff
"""

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, MAPE."""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": f"{round(mape, 2)}%"}


def calculate_coverage(y_true, y_lower, y_upper):
    """Calculate prediction interval coverage."""
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    return round(in_interval.mean() * 100, 1)


def evaluate_all_models():
    """Evaluate LightGBM, XGBoost, and ensemble."""
    print("Loading models and data...")
    df = pd.read_csv(DATA_DIR / "demand.csv", parse_dates=["date"])
    lgb_model = joblib.load(MODEL_DIR / "lgb_model.joblib")
    xgb_model = joblib.load(MODEL_DIR / "xgb_model.joblib")
    feature_cols = joblib.load(MODEL_DIR / "feature_cols.joblib")

    from train_forecaster import engineer_features
    df_feat = engineer_features(df)

    split_idx = int(len(df_feat) * 0.8)
    X_val = df_feat.iloc[split_idx:][feature_cols]
    y_val = df_feat.iloc[split_idx:]["demand"]

    lgb_pred = lgb_model.predict(X_val)
    xgb_pred = xgb_model.predict(X_val)
    ensemble_pred = 0.5 * lgb_pred + 0.5 * xgb_pred

    std_pred = 0.5 * np.abs(lgb_pred - xgb_pred) + 10
    lgb_lower = lgb_pred - 1.645 * std_pred
    lgb_upper = lgb_pred + 1.645 * std_pred

    results = {
        "LightGBM": {"pred": lgb_pred, "metrics": calculate_metrics(y_val.values, lgb_pred)},
        "XGBoost": {"pred": xgb_pred, "metrics": calculate_metrics(y_val.values, xgb_pred)},
        "Ensemble": {"pred": ensemble_pred, "metrics": calculate_metrics(y_val.values, ensemble_pred)},
    }

    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)

    metrics_df = pd.DataFrame(
        {name: res["metrics"] for name, res in results.items()}
    ).T
    metrics_df.index.name = "Model"
    print(metrics_df.to_string())

    coverage = calculate_coverage(y_val.values, lgb_lower, lgb_upper)
    print(f"\nLightGBM 90% Coverage: {coverage}%")

    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv")
    print(f"\nMetrics saved to {OUTPUT_DIR / 'model_metrics.csv'}")

    return y_val, results


def plot_forecast_vs_actual(y_val, results):
    """Plot forecast vs actual using Plotly."""
    sample_size = min(500, len(y_val))
    sample_idx = np.random.choice(len(y_val), sample_size, replace=False)
    sample_idx = np.sort(sample_idx)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("LightGBM", "XGBoost", "Ensemble", "All Models Comparison"),
    )

    colors = {"LightGBM": "#2196F3", "XGBoost": "#FF5722", "Ensemble": "#4CAF50"}

    for idx, (name, res) in enumerate(results.items()):
        row, col = divmod(idx, 2)
        fig.add_trace(
            go.Scatter(x=list(range(sample_size)), y=y_val.values[sample_idx],
                       name="Actual", line=dict(color="black", width=1), showlegend=(idx == 0)),
            row=row + 1, col=col + 1,
        )
        fig.add_trace(
            go.Scatter(x=list(range(sample_size)), y=res["pred"][sample_idx],
                       name=name, line=dict(color=colors[name], width=1), showlegend=(idx == 0)),
            row=row + 1, col=col + 1,
        )

    fig.add_trace(
        go.Scatter(x=list(range(sample_size)), y=y_val.values[sample_idx],
                   name="Actual", line=dict(color="black", width=1)),
        row=2, col=2,
    )
    for name, res in results.items():
        fig.add_trace(
            go.Scatter(x=list(range(sample_size)), y=res["pred"][sample_idx],
                       name=name, line=dict(color=colors[name], width=1)),
            row=2, col=2,
        )

    fig.update_layout(height=800, width=1200, title_text="Forecast vs Actual")
    fig.write_html(OUTPUT_DIR / "forecast_comparison.html")
    print(f"Interactive plot saved to {OUTPUT_DIR / 'forecast_comparison.html'}")


def plot_residual_analysis(y_val, results):
    """Plot residual analysis."""
    residuals = y_val.values - results["Ensemble"]["pred"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].hist(residuals, bins=50, color="#2196F3", edgecolor="white", alpha=0.8)
    axes[0, 0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0, 0].set_title("Residual Distribution")
    axes[0, 0].set_xlabel("Residual")
    axes[0, 0].set_ylabel("Frequency")

    axes[0, 1].scatter(results["Ensemble"]["pred"], residuals, alpha=0.3, s=10, color="#FF5722")
    axes[0, 1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0, 1].set_title("Residuals vs Predicted")
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("Residual")

    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot")

    axes[1, 1].plot(residuals[:200], color="#4CAF50", linewidth=0.8)
    axes[1, 1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1, 1].set_title("Residuals Over Time (First 200)")
    axes[1, 1].set_xlabel("Index")
    axes[1, 1].set_ylabel("Residual")

    plt.suptitle("Ensemble Model - Residual Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "residual_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Residual analysis saved to {OUTPUT_DIR / 'residual_analysis.png'}")


def plot_feature_importance():
    """Plot feature importance from LightGBM."""
    lgb_model = joblib.load(MODEL_DIR / "lgb_model.joblib")
    feature_cols = joblib.load(MODEL_DIR / "feature_cols.joblib")

    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": lgb_model.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(importance)))
    ax.barh(importance["feature"], importance["importance"], color=colors)
    ax.set_title("LightGBM Feature Importance", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Feature importance saved to {OUTPUT_DIR / 'feature_importance.png'}")


def plot_demand_heatmap():
    """Plot demand heatmap by product and month."""
    df = pd.read_csv(DATA_DIR / "demand.csv", parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)

    pivot = df.pivot_table(values="demand", index="product_id", columns="month", aggfunc="mean")
    sample_products = pivot.sample(min(20, len(pivot)), random_state=42).sort_index()

    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(sample_products, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Avg Daily Demand"})
    ax.set_title("Average Daily Demand by Product and Month", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Product")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "demand_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Demand heatmap saved to {OUTPUT_DIR / 'demand_heatmap.png'}")


def main():
    print("=" * 60)
    print("DEMAND FORECASTING MODEL EVALUATION")
    print("Author: Jeffrey Appiagyei | GitHub: boakyejeff")
    print("=" * 60)

    y_val, results = evaluate_all_models()

    print("\nGenerating visualizations...")
    plot_forecast_vs_actual(y_val, results)
    plot_residual_analysis(y_val, results)
    plot_feature_importance()
    plot_demand_heatmap()

    print("\n" + "=" * 60)
    print("Evaluation complete! All outputs saved to outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
