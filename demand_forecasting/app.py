# ============================================================
# app.py  –  Streamlit Dashboard
# Run with:  streamlit run app.py
# ============================================================

import os, sys, io
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils.preprocess  import load_and_clean, get_feature_columns
from utils.evaluate    import compute_metrics
from utils.stock_advisor import batch_recommend

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Demand Forecasting System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
      background: #F0F4FF;
      border-radius: 10px;
      padding: 16px 20px;
      border-left: 5px solid #2196F3;
      margin-bottom: 10px;
  }
  .metric-value { font-size: 2rem; font-weight: bold; color: #2196F3; }
  .metric-label { font-size: 0.85rem; color: #555; margin-top: 2px; }
  .status-badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 20px;
      font-weight: 600;
      font-size: 0.85rem;
  }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# Helper functions
# ═════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model():
    """Load the saved best model from disk (cached across reruns)."""
    path = os.path.join(BASE_DIR, "models", "best_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def predict(df_clean: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """Run inference and append a 'Predicted' column."""
    model    = model_bundle["model"]
    features = model_bundle["features"]
    preds    = model.predict(df_clean[features])
    df_out   = df_clean.copy()
    df_out["Predicted"] = np.round(preds, 1)
    return df_out


def fig_to_bytes(fig) -> bytes:
    """Convert a Matplotlib figure to PNG bytes for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


def plot_av_pred(y_true, y_pred, n=300):
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(min(n, len(y_true)))
    ax.plot(x, np.array(y_true)[:n],  label="Actual",    color="#2196F3", lw=1.5)
    ax.plot(x, np.array(y_pred)[:n],  label="Predicted", color="#FF5722",
            lw=1.5, linestyle="--")
    ax.fill_between(x, np.array(y_true)[:n], np.array(y_pred)[:n],
                    alpha=0.08, color="grey")
    ax.set_title("Actual vs Predicted Demand", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Sales Quantity")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_monthly(df_pred):
    monthly = df_pred.groupby("Month").agg(
        Actual    = ("Sales_Quantity", "sum"),
        Predicted = ("Predicted",      "sum"),
    ).reset_index()
    mn = ["Jan","Feb","Mar","Apr","May","Jun",
          "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["Month_Name"] = monthly["Month"].apply(lambda m: mn[m-1])
    x, w = np.arange(len(monthly)), 0.38

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x-w/2, monthly["Actual"],    w, label="Actual",    color="#2196F3", edgecolor="white")
    ax.bar(x+w/2, monthly["Predicted"], w, label="Predicted", color="#FF5722",
           edgecolor="white", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(monthly["Month_Name"])
    ax.set_title("Monthly Actual vs Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales Quantity")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_trend(df):
    daily = df.groupby("Date")["Sales_Quantity"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(daily["Date"], daily["Sales_Quantity"], color="#2196F3", lw=1.2)
    ax.fill_between(daily["Date"], daily["Sales_Quantity"], alpha=0.15, color="#2196F3")
    ax.set_title("Daily Sales Trend", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Sales")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════
# Sidebar
# ═════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/combo-chart--v1.png", width=80)
    st.title("📦 Demand Forecasting")
    st.caption("AI-powered inventory intelligence")

    st.markdown("---")
    page = st.radio("Navigation",
                    ["🏠 Home", "📊 EDA", "🤖 Predictions", "📦 Stock Advice", "📥 Download Report"])

    st.markdown("---")
    st.markdown("**Upload Dataset**")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    st.markdown("---")
    st.markdown("**Stock Settings**")
    lead_time = st.slider("Lead Time (days)", 1, 14, 3)
    safety    = st.slider("Safety Buffer (%)", 5, 50, 20)

    st.markdown("---")
    st.info("ℹ️ Run `python train.py` once before using predictions.")


# ═════════════════════════════════════════════════════════════
# Load data
# ═════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def cached_load(file_bytes):
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as f:
        f.write(file_bytes)
        tmp = f.name
    df = load_and_clean(tmp)
    os.unlink(tmp)
    return df


default_path = os.path.join(BASE_DIR, "data", "retail_sales.csv")

if uploaded:
    with st.spinner("Loading uploaded dataset …"):
        df = cached_load(uploaded.read())
    st.sidebar.success(f"✅ Loaded {len(df):,} rows")
elif os.path.exists(default_path):
    with st.spinner("Loading default dataset …"):
        df = cached_load(open(default_path, "rb").read())
else:
    df = None

model_bundle = load_model()


# ═════════════════════════════════════════════════════════════
# Pages
# ═════════════════════════════════════════════════════════════

# ── HOME ──────────────────────────────────────────────────────
if "Home" in page:
    st.title("🏠 Demand Forecasting System")
    st.markdown("""
    Welcome! This system uses **Machine Learning** to predict future product demand,
    helping businesses make better inventory decisions.

    **How to use:**
    1. Upload your CSV (or use the default sample dataset)
    2. Navigate to **EDA** to explore the data
    3. Go to **Predictions** to see model output
    4. Check **Stock Advice** for actionable recommendations
    5. Download the full report from the last tab
    """)

    if df is not None:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows",      f"{len(df):,}")
        c2.metric("Products",        df["Product_ID"].nunique())
        c3.metric("Date Range",      f"{df['Date'].min().date()} → {df['Date'].max().date()}")
        c4.metric("Avg Daily Sales", f"{df['Sales_Quantity'].mean():.1f}")

        st.subheader("Sales Trend")
        st.pyplot(plot_trend(df))
    else:
        st.warning("No dataset loaded. Please upload a CSV or run "
                   "`python data/generate_dataset.py` first.")


# ── EDA ───────────────────────────────────────────────────────
elif "EDA" in page:
    st.title("📊 Exploratory Data Analysis")

    if df is None:
        st.warning("Please load a dataset first.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Monthly Sales", "Product Sales", "Weekday Sales", "Correlation"])

    with tab1:
        monthly = df.groupby("Month")["Sales_Quantity"].mean().reset_index()
        mn = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly["Month_Name"] = monthly["Month"].apply(lambda m: mn[m-1])
        fig, ax = plt.subplots(figsize=(10, 4))
        bars = ax.bar(monthly["Month_Name"], monthly["Sales_Quantity"],
                      color="#2196F3", edgecolor="white")
        peak = monthly["Sales_Quantity"].idxmax()
        bars[peak].set_color("#FF5722")
        ax.set_title("Average Sales by Month")
        ax.set_ylabel("Avg Sales Quantity")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("🔴 Orange bar = peak month")

    with tab2:
        prod = df.groupby("Product_ID")["Sales_Quantity"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(prod.index, prod.values, color="#2196F3", edgecolor="white")
        ax.set_title("Total Sales by Product")
        ax.set_xlabel("Total Sales Quantity")
        fig.tight_layout()
        st.pyplot(fig)

    with tab3:
        import seaborn as sns
        dn = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        df2 = df.copy()
        df2["Day_Name"] = df2["Weekday"].apply(lambda d: dn[d])
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.boxplot(data=df2, x="Day_Name", y="Sales_Quantity",
                    order=dn, palette="Blues", ax=ax,
                    flierprops=dict(marker="o", markersize=2, alpha=0.3))
        ax.set_title("Sales Distribution by Day of Week")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        st.pyplot(fig)

    with tab4:
        fc = get_feature_columns() + ["Sales_Quantity"]
        corr = df[fc].corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        import seaborn as sns
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, linewidths=0.5, ax=ax, annot_kws={"size": 9})
        ax.set_title("Feature Correlation Heatmap")
        fig.tight_layout()
        st.pyplot(fig)


# ── PREDICTIONS ───────────────────────────────────────────────
elif "Prediction" in page:
    st.title("🤖 Demand Predictions")

    if df is None:
        st.warning("Please load a dataset first.")
        st.stop()

    if model_bundle is None:
        st.error("No trained model found. Run `python train.py` first.")
        st.stop()

    st.info(f"Using model: **{model_bundle['name']}**  |  "
            f"R² = {model_bundle['metrics']['R2']}  |  "
            f"MAE = {model_bundle['metrics']['MAE']}")

    with st.spinner("Running predictions …"):
        df_pred = predict(df, model_bundle)

    # Metrics
    m = compute_metrics(df_pred["Sales_Quantity"], df_pred["Predicted"])
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE",  m["MAE"],  help="Mean Absolute Error – lower is better")
    c2.metric("RMSE", m["RMSE"], help="Root Mean Squared Error – lower is better")
    c3.metric("R²",   m["R2"],   help="Coefficient of determination – closer to 1 is better")

    st.subheader("Actual vs Predicted Demand")
    fig1 = plot_av_pred(df_pred["Sales_Quantity"].values,
                        df_pred["Predicted"].values)
    st.pyplot(fig1)

    st.subheader("Monthly Forecast")
    fig2 = plot_monthly(df_pred)
    st.pyplot(fig2)

    st.subheader("Prediction Table (first 100 rows)")
    show_cols = ["Date","Product_ID","Sales_Quantity","Predicted"]
    if "Store_ID" in df_pred.columns:
        show_cols.insert(2, "Store_ID")
    st.dataframe(df_pred[show_cols].head(100), use_container_width=True)


# ── STOCK ADVICE ──────────────────────────────────────────────
elif "Stock" in page:
    st.title("📦 Stock Recommendations")

    if df is None:
        st.warning("Please load a dataset first.")
        st.stop()

    if model_bundle is None:
        st.error("No trained model found. Run `python train.py` first.")
        st.stop()

    df_pred = predict(df, model_bundle)
    products = sorted(df_pred["Product_ID"].unique())

    st.markdown("**Set current stock levels for each product:**")
    stock_map = {}
    cols = st.columns(min(5, len(products)))
    for i, pid in enumerate(products):
        with cols[i % 5]:
            stock_map[pid] = st.number_input(pid, min_value=0, value=500, step=50)

    if st.button("🔍 Generate Recommendations", use_container_width=True):
        recs = batch_recommend(df_pred, stock_map,
                               lead_time_days=lead_time)
        st.markdown("---")
        for _, row in recs.iterrows():
            with st.expander(f"{row['product_id']}  –  {row['status']}"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Daily Demand",  row["predicted_demand"])
                col2.metric("Reorder Point",     row["reorder_point"])
                col3.metric("Recommended Order", row["recommended_order"])
                st.info(row["message"])

        st.markdown("---")
        st.subheader("Summary Table")
        st.dataframe(recs.drop(columns=["message"]), use_container_width=True)


# ── DOWNLOAD REPORT ───────────────────────────────────────────
elif "Download" in page:
    st.title("📥 Download Report")

    report_dir = os.path.join(BASE_DIR, "reports")
    graphs = [f for f in os.listdir(report_dir)
              if f.endswith(".png")] if os.path.exists(report_dir) else []

    if not graphs:
        st.warning("No report graphs found yet. Run `python train.py` first.")
    else:
        st.success(f"Found {len(graphs)} report file(s).")
        for g in sorted(graphs):
            path = os.path.join(report_dir, g)
            img  = open(path, "rb").read()
            st.image(path, caption=g.replace("_", " ").replace(".png", "").title(),
                     use_column_width=True)
            st.download_button(
                label=f"⬇️ Download {g}",
                data=img,
                file_name=g,
                mime="image/png",
                key=g,
            )

    if df is not None and model_bundle is not None:
        st.markdown("---")
        st.subheader("Download Prediction CSV")
        df_pred = predict(df, model_bundle)
        csv = df_pred.to_csv(index=False).encode()
        st.download_button("⬇️ Download predictions.csv", csv,
                           "predictions.csv", "text/csv")

    st.markdown("---")
    st.subheader("Model Information")
    if model_bundle:
        st.json({
            "model_name": model_bundle["name"],
            "features":   model_bundle["features"],
            "metrics":    model_bundle["metrics"],
        })
