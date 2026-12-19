# ============================================================
# utils/eda.py
# Purpose: Exploratory Data Analysis – produces and saves
#          graphs that help understand the dataset before
#          training the model.
# ============================================================

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import os

# ── Consistent colour palette ─────────────────────────────────
PALETTE = "viridis"
PRIMARY  = "#2196F3"
ACCENT   = "#FF5722"
BG       = "#F8F9FA"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig, filename: str):
    """Save figure to the reports folder and close it."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[EDA] Saved → {path}")
    return path


# ── 1. Overall Sales Trend ────────────────────────────────────
def plot_sales_trend(df: pd.DataFrame) -> str:
    """Line chart of total daily sales across the full date range."""
    daily = df.groupby("Date")["Sales_Quantity"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(daily["Date"], daily["Sales_Quantity"],
            color=PRIMARY, linewidth=1.2, alpha=0.85)
    ax.fill_between(daily["Date"], daily["Sales_Quantity"],
                    alpha=0.15, color=PRIMARY)

    ax.set_title("Overall Daily Sales Trend", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Sales Quantity")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "sales_trend.png")


# ── 2. Monthly Average Sales ──────────────────────────────────
def plot_monthly_sales(df: pd.DataFrame) -> str:
    """Bar chart of average sales per calendar month (1–12)."""
    monthly = df.groupby("Month")["Sales_Quantity"].mean().reset_index()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["Month_Name"] = monthly["Month"].apply(lambda m: month_names[m-1])

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG)
    ax.set_facecolor(BG)
    bars = ax.bar(monthly["Month_Name"], monthly["Sales_Quantity"],
                  color=PRIMARY, edgecolor="white", linewidth=0.8)

    # Highlight the peak month
    peak_idx = monthly["Sales_Quantity"].idxmax()
    bars[peak_idx].set_color(ACCENT)

    ax.set_title("Average Sales by Month", fontsize=16, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Sales Quantity")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "monthly_sales.png")


# ── 3. Product-wise Sales ─────────────────────────────────────
def plot_product_sales(df: pd.DataFrame) -> str:
    """Horizontal bar chart of total sales per product."""
    prod = df.groupby("Product_ID")["Sales_Quantity"].sum().sort_values()

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.barh(prod.index, prod.values, color=PRIMARY, edgecolor="white")
    ax.set_title("Total Sales by Product", fontsize=16, fontweight="bold")
    ax.set_xlabel("Total Sales Quantity")
    ax.set_ylabel("Product ID")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "product_sales.png")


# ── 4. Weekday Distribution ───────────────────────────────────
def plot_weekday_sales(df: pd.DataFrame) -> str:
    """Box plot showing sales distribution for each day of the week."""
    day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    df2 = df.copy()
    df2["Day_Name"] = df2["Weekday"].apply(lambda d: day_names[d])
    order = day_names

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG)
    ax.set_facecolor(BG)
    sns.boxplot(data=df2, x="Day_Name", y="Sales_Quantity",
                order=order, palette="Blues", ax=ax,
                flierprops=dict(marker="o", markersize=2, alpha=0.3))
    ax.set_title("Sales Distribution by Day of Week", fontsize=16, fontweight="bold")
    ax.set_xlabel("Day")
    ax.set_ylabel("Sales Quantity")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "weekday_sales.png")


# ── 5. Correlation Heatmap ────────────────────────────────────
def plot_correlation(df: pd.DataFrame, feature_cols: list) -> str:
    """Heatmap of Pearson correlations among numeric features."""
    corr_cols = feature_cols + ["Sales_Quantity"]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG)
    ax.set_facecolor(BG)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "correlation_heatmap.png")


def run_full_eda(df: pd.DataFrame, feature_cols: list):
    """Run all EDA plots and return a dict of {name: filepath}."""
    print("[EDA] Generating exploratory analysis plots …")
    return {
        "Sales Trend":        plot_sales_trend(df),
        "Monthly Sales":      plot_monthly_sales(df),
        "Product Sales":      plot_product_sales(df),
        "Weekday Sales":      plot_weekday_sales(df),
        "Correlation":        plot_correlation(df, feature_cols),
    }
