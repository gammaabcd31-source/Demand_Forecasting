# ============================================================
# utils/stock_advisor.py
# Purpose: Translates demand predictions into plain-English
#          stock recommendations for business users.
# ============================================================

import pandas as pd
import numpy as np


def recommend(product_id: str,
              predicted_demand: float,
              current_stock: float,
              lead_time_days: int = 3,
              safety_factor: float = 1.20) -> dict:
    """
    Generate a stock recommendation for a single product.

    Parameters
    ----------
    product_id       : str   – e.g. 'P001'
    predicted_demand : float – Forecasted daily sales quantity
    current_stock    : float – Units currently in warehouse
    lead_time_days   : int   – Days it takes to restock (default 3)
    safety_factor    : float – Buffer multiplier (default 1.20 = 20 % buffer)

    Returns
    -------
    dict with keys:
        product_id, predicted_demand, reorder_point,
        recommended_order, status, message
    """
    # Reorder point = demand needed to cover the lead-time window + safety
    reorder_point = predicted_demand * lead_time_days * safety_factor
    recommended_order = max(0, reorder_point - current_stock)

    if current_stock >= reorder_point * 1.5:
        status  = "🟢 Overstocked"
        message = (
            f"Current stock ({current_stock:.0f} units) is well above the "
            f"reorder point ({reorder_point:.0f}). "
            "Consider pausing orders to reduce holding costs."
        )
    elif current_stock >= reorder_point:
        status  = "✅ Adequate"
        message = (
            f"Stock levels look healthy for {product_id}. "
            f"Monitor closely; reorder in ~{lead_time_days} days if demand holds."
        )
    elif current_stock > 0:
        status  = "🟡 Low Stock"
        message = (
            f"Stock ({current_stock:.0f}) is below the reorder point "
            f"({reorder_point:.0f}). "
            f"Place an order of approximately {recommended_order:.0f} units soon."
        )
    else:
        status  = "🔴 Out of Stock"
        message = (
            f"{product_id} is out of stock! "
            f"Immediately order {recommended_order:.0f} units to cover demand."
        )

    return {
        "product_id":        product_id,
        "predicted_demand":  round(predicted_demand, 1),
        "reorder_point":     round(reorder_point, 1),
        "recommended_order": round(recommended_order, 1),
        "status":            status,
        "message":           message,
    }


def batch_recommend(df_pred: pd.DataFrame,
                    stock_map: dict,
                    lead_time_days: int = 3) -> pd.DataFrame:
    """
    Generate recommendations for multiple products at once.

    Parameters
    ----------
    df_pred       : DataFrame with columns ['Product_ID', 'Predicted']
    stock_map     : dict {product_id: current_stock_units}
    lead_time_days: int

    Returns
    -------
    pd.DataFrame with one row per product
    """
    avg_demand = (df_pred.groupby("Product_ID")["Predicted"]
                          .mean()
                          .reset_index()
                          .rename(columns={"Predicted": "Avg_Daily_Demand"}))

    results = []
    for _, row in avg_demand.iterrows():
        pid   = row["Product_ID"]
        stock = stock_map.get(pid, 0)
        rec   = recommend(pid, row["Avg_Daily_Demand"], stock, lead_time_days)
        results.append(rec)

    return pd.DataFrame(results)
