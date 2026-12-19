# ============================================================
# utils/evaluate.py
# Purpose: Model evaluation helpers – metrics + result plots.
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BG     = "#F8F9FA"
COLOR1 = "#2196F3"   # Actual
COLOR2 = "#FF5722"   # Predicted


def compute_metrics(y_true, y_pred) -> dict:
    """
    Calculate MAE, RMSE, and R² for a set of predictions.

    Parameters
    ----------
    y_true : array-like  – Ground-truth sales quantities
    y_pred : array-like  – Model predictions

    Returns
    -------
    dict with keys: MAE, RMSE, R2
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def plot_actual_vs_predicted(y_true, y_pred, n_samples: int = 200) -> str:
    """
    Line plot comparing a sample of actual vs predicted values.

    Parameters
    ----------
    y_true    : array-like – True values
    y_pred    : array-like – Predicted values
    n_samples : int        – Number of points to plot (avoids clutter)
    """
    y_true = np.array(y_true)[:n_samples]
    y_pred = np.array(y_pred)[:n_samples]
    x      = np.arange(len(y_true))

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(x, y_true, label="Actual",    color=COLOR1, linewidth=1.5)
    ax.plot(x, y_pred, label="Predicted", color=COLOR2, linewidth=1.5,
            linestyle="--", alpha=0.85)
    ax.fill_between(x, y_true, y_pred, alpha=0.08, color="grey")

    ax.set_title("Actual vs Predicted Demand", fontsize=16, fontweight="bold")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Sales Quantity")
    ax.legend(fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "actual_vs_predicted.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[Evaluate] Saved → {path}")
    return path


def plot_monthly_forecast(df_test, y_pred) -> str:
    """
    Bar chart of total monthly actual vs predicted demand on test data.

    Parameters
    ----------
    df_test : pd.DataFrame – Test split (must contain 'Month', 'Sales_Quantity')
    y_pred  : array-like   – Predictions aligned with df_test rows
    """
    import pandas as pd
    df = df_test.copy()
    df["Predicted"] = y_pred
    monthly = df.groupby("Month").agg(
        Actual    = ("Sales_Quantity", "sum"),
        Predicted = ("Predicted",      "sum"),
    ).reset_index()

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["Month_Name"] = monthly["Month"].apply(lambda m: month_names[m-1])

    x     = np.arange(len(monthly))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.bar(x - width/2, monthly["Actual"],    width, label="Actual",    color=COLOR1, edgecolor="white")
    ax.bar(x + width/2, monthly["Predicted"], width, label="Predicted", color=COLOR2, edgecolor="white", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(monthly["Month_Name"])
    ax.set_title("Monthly Actual vs Forecast", fontsize=16, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales Quantity")
    ax.legend(fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "monthly_forecast.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[Evaluate] Saved → {path}")
    return path
