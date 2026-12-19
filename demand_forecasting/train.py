# ============================================================
# train.py
# Purpose: Main training pipeline.
#   1. Generate (or load) the retail dataset
#   2. Clean & engineer features
#   3. Run EDA
#   4. Train Random Forest + XGBoost models
#   5. Evaluate both and save the best one
#   6. Save result graphs to reports/
# ============================================================

import os, sys
import subprocess
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ── Path setup ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "retail_sales.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from utils.preprocess   import load_and_clean, get_feature_columns
from utils.eda          import run_full_eda
from utils.evaluate     import compute_metrics, plot_actual_vs_predicted, plot_monthly_forecast


# ─────────────────────────────────────────────────────────────
# STEP 0  Generate dataset if it does not exist
# ─────────────────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("[Train] Dataset not found – generating …")
    subprocess.run([sys.executable,
                    os.path.join(BASE_DIR, "data", "generate_dataset.py")],
                   check=True)

# ─────────────────────────────────────────────────────────────
# STEP 1  Load & Clean
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 1: Data Loading & Cleaning ===")
df = load_and_clean(DATA_PATH)
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"Missing values remaining:\n{df.isnull().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 2  EDA
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 2: Exploratory Data Analysis ===")
FEATURE_COLS = get_feature_columns()
eda_paths = run_full_eda(df, FEATURE_COLS)
for name, path in eda_paths.items():
    print(f"  {name}: {path}")

# ─────────────────────────────────────────────────────────────
# STEP 3  Train / Test split
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 3: Train/Test Split (80/20) ===")
X = df[FEATURE_COLS]
y = df["Sales_Quantity"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  Training samples : {len(X_train):,}")
print(f"  Test samples     : {len(X_test):,}")

# ─────────────────────────────────────────────────────────────
# STEP 4  Train models
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 4: Training Models ===")

# ── Random Forest ─────────────────────────────────────────────
print("  Training Random Forest …")
rf = RandomForestRegressor(
    n_estimators=100,   # Number of trees
    max_depth=12,       # Prevents over-fitting
    random_state=42,
    n_jobs=-1,          # Use all CPU cores
)
rf.fit(X_train, y_train)
rf_pred   = rf.predict(X_test)
rf_metrics = compute_metrics(y_test, rf_pred)
print(f"  Random Forest  → MAE={rf_metrics['MAE']}, "
      f"RMSE={rf_metrics['RMSE']}, R²={rf_metrics['R2']}")

# ── XGBoost ───────────────────────────────────────────────────
try:
    from xgboost import XGBRegressor
    print("  Training XGBoost …")
    xgb = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)
    xgb_pred    = xgb.predict(X_test)
    xgb_metrics = compute_metrics(y_test, xgb_pred)
    print(f"  XGBoost        → MAE={xgb_metrics['MAE']}, "
          f"RMSE={xgb_metrics['RMSE']}, R²={xgb_metrics['R2']}")
    xgb_available = True
except ImportError:
    print("  [WARN] XGBoost not installed – skipping. "
          "Run: pip install xgboost")
    xgb_available = False
    xgb_metrics   = {"R2": -999}

# ─────────────────────────────────────────────────────────────
# STEP 5  Select & save best model
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 5: Model Selection ===")
if xgb_available and xgb_metrics["R2"] > rf_metrics["R2"]:
    best_model   = xgb
    best_name    = "XGBoost"
    best_pred    = xgb_pred
    best_metrics = xgb_metrics
else:
    best_model   = rf
    best_name    = "RandomForest"
    best_pred    = rf_pred
    best_metrics = rf_metrics

print(f"  ✅ Best model: {best_name}")
print(f"     MAE  = {best_metrics['MAE']}")
print(f"     RMSE = {best_metrics['RMSE']}")
print(f"     R²   = {best_metrics['R2']}")

# Save model + metadata
model_path = os.path.join(MODEL_DIR, "best_model.pkl")
joblib.dump({"model": best_model, "name": best_name,
             "features": FEATURE_COLS, "metrics": best_metrics},
            model_path)
print(f"  Model saved → {model_path}")

# ─────────────────────────────────────────────────────────────
# STEP 6  Result graphs
# ─────────────────────────────────────────────────────────────
print("\n=== STEP 6: Generating Result Graphs ===")
df_test = df.loc[X_test.index].copy()   # Align test rows with DataFrame

plot_actual_vs_predicted(y_test.values, best_pred)

plot_monthly_forecast(df_test, best_pred)

print("\n✅  Training complete! Check the reports/ folder for all graphs.")
