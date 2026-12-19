# ============================================================
# generate_dataset.py
# Purpose: Creates a synthetic retail sales dataset for testing
#          the Demand Forecasting System.
# Run this once to produce data/retail_sales.csv
# ============================================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Seed for reproducibility
np.random.seed(42)

# ── Configuration ────────────────────────────────────────────
START_DATE   = datetime(2022, 1, 1)
END_DATE     = datetime(2024, 12, 31)
PRODUCTS     = [f"P{str(i).zfill(3)}" for i in range(1, 11)]   # P001 – P010
STORES       = [f"S{str(i).zfill(2)}" for i in range(1, 6)]    # S01  – S05
MISSING_RATE = 0.03   # 3 % of rows will have a missing Sales_Quantity

# ── Date range ───────────────────────────────────────────────
date_range = pd.date_range(START_DATE, END_DATE, freq="D")

rows = []
for date in date_range:
    for product in PRODUCTS:
        for store in STORES:
            # Base demand varies by product
            base_demand = np.random.randint(20, 80)

            # Seasonal boost (summer & Dec spike)
            month = date.month
            seasonal = 1.0
            if month in [6, 7, 8]:          # Summer
                seasonal = 1.3
            elif month == 12:               # December / holiday
                seasonal = 1.6
            elif month in [1, 2]:           # Slow months
                seasonal = 0.8

            # Weekend lift
            weekend = 1.2 if date.weekday() >= 5 else 1.0

            # Random noise
            noise = np.random.normal(1.0, 0.1)

            sales = int(base_demand * seasonal * weekend * noise)
            sales = max(0, sales)   # No negative sales

            rows.append({
                "Date":           date.strftime("%Y-%m-%d"),
                "Product_ID":     product,
                "Store_ID":       store,
                "Sales_Quantity": sales,
            })

df = pd.DataFrame(rows)

# Introduce random missing values
mask = np.random.rand(len(df)) < MISSING_RATE
df.loc[mask, "Sales_Quantity"] = np.nan

# Save
out_path = os.path.join(os.path.dirname(__file__), "retail_sales.csv")
df.to_csv(out_path, index=False)
print(f"Dataset saved → {out_path}")
print(f"Shape: {df.shape}  |  Missing values: {df['Sales_Quantity'].isna().sum()}")
