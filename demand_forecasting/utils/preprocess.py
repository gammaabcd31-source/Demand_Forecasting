# ============================================================
# utils/preprocess.py
# Purpose: All data-cleaning and feature-engineering steps.
#          Called by both train.py and the Streamlit app.
# ============================================================

import pandas as pd
import numpy as np


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load a CSV file, clean it, and return a ready-to-use DataFrame.

    Steps:
      1. Read CSV
      2. Parse 'Date' column → datetime
      3. Drop rows where Date or Product_ID is missing
      4. Fill missing Sales_Quantity with the product-level median
      5. Remove negative sales (data-entry errors)
      6. Extract date features (Day, Month, Year, Weekday, Quarter)
      7. Encode Product_ID and Store_ID as integer codes

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with engineered features.
    """

    # ── 1. Load ──────────────────────────────────────────────
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df):,} rows, {df.shape[1]} columns.")

    # ── 2. Parse dates ───────────────────────────────────────
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # ── 3. Drop rows with no date or product ─────────────────
    df.dropna(subset=["Date", "Product_ID"], inplace=True)

    # ── 4. Fill missing Sales_Quantity ───────────────────────
    missing_before = df["Sales_Quantity"].isna().sum()
    df["Sales_Quantity"] = df.groupby("Product_ID")["Sales_Quantity"].transform(
        lambda x: x.fillna(x.median())
    )
    # Fallback: if a product has ALL missing values, use global median
    global_median = df["Sales_Quantity"].median()
    df["Sales_Quantity"] = df["Sales_Quantity"].fillna(global_median)
    print(f"[INFO] Filled {missing_before} missing Sales_Quantity values.")

    # ── 5. Remove impossible negative sales ──────────────────
    df = df[df["Sales_Quantity"] >= 0].copy()

    # ── 6. Date feature extraction ───────────────────────────
    df["Day"]     = df["Date"].dt.day
    df["Month"]   = df["Date"].dt.month
    df["Year"]    = df["Date"].dt.year
    df["Weekday"] = df["Date"].dt.weekday      # 0 = Monday … 6 = Sunday
    df["Quarter"] = df["Date"].dt.quarter
    df["Is_Weekend"] = (df["Weekday"] >= 5).astype(int)

    # ── 7. Encode categorical IDs ─────────────────────────────
    df["Product_Code"] = df["Product_ID"].astype("category").cat.codes
    if "Store_ID" in df.columns:
        df["Store_Code"] = df["Store_ID"].astype("category").cat.codes
    else:
        df["Store_Code"] = 0   # Default when Store_ID is absent

    print(f"[INFO] Cleaned DataFrame: {df.shape[0]:,} rows, {df.shape[1]} columns.")
    return df


def get_feature_columns() -> list:
    """
    Return the list of feature column names used for model training.
    Keeping this in one place avoids mismatches between train & predict.
    """
    return [
        "Day", "Month", "Year", "Weekday",
        "Quarter", "Is_Weekend",
        "Product_Code", "Store_Code",
    ]
