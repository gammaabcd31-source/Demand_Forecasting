# AI-Based Demand Forecasting System
### College Project Report – AI Foundations Course

---

## 1. Problem Statement

Retail businesses frequently suffer from **inventory imbalances**:

- **Overstocking** ties up capital in unsold goods, increases storage costs, and leads to waste (especially for perishables).
- **Understocking** results in missed sales, dissatisfied customers, and reputational damage.

Traditional methods (e.g., gut-feel ordering, simple moving averages) fail to account for complex demand drivers like seasonality, weekday effects, and product-specific trends.

**The goal of this project** is to build an AI-powered Demand Forecasting System that analyses historical sales data and predicts future product demand, enabling businesses to make data-driven inventory decisions.

---

## 2. Objectives

1. Collect and preprocess a retail sales dataset containing Date, Product ID, Store ID, and Sales Quantity.
2. Perform Exploratory Data Analysis (EDA) to uncover demand patterns.
3. Engineer date-based features to capture temporal signals.
4. Train and compare two ML regression models (Random Forest and XGBoost).
5. Evaluate model performance using MAE, RMSE, and R².
6. Deploy an interactive Streamlit dashboard for non-technical stakeholders.
7. Generate stock recommendations from demand predictions.
8. Produce downloadable analysis reports.

---

## 3. Methodology

### 3.1 Data Collection
A synthetic retail sales dataset is programmatically generated (`data/generate_dataset.py`) covering:
- 3 years of daily sales (2022–2024)
- 10 products × 5 stores = 50 combinations per day
- Realistic seasonality, weekend boosts, and 3 % random missing values

### 3.2 Data Cleaning
- Parse `Date` column to datetime
- Drop rows with null Date or Product_ID
- Fill missing `Sales_Quantity` using **product-level median** (robust to outliers)
- Remove negative sales (data-entry errors)

### 3.3 Feature Engineering
| Feature       | Description                              |
|---------------|------------------------------------------|
| `Day`         | Day of month (1–31)                      |
| `Month`       | Calendar month (1–12)                    |
| `Year`        | Four-digit year                          |
| `Weekday`     | Day of week (0=Mon … 6=Sun)              |
| `Quarter`     | Business quarter (1–4)                   |
| `Is_Weekend`  | 1 if Saturday/Sunday, else 0             |
| `Product_Code`| Integer encoding of Product_ID           |
| `Store_Code`  | Integer encoding of Store_ID             |

### 3.4 Model Training
**Train/Test split:** 80 % training, 20 % testing (random split, seed=42)

**Random Forest Regressor**
- Ensemble of 100 decision trees
- Each tree trained on a bootstrap sample
- Final prediction = average of all trees
- Hyperparameters: `n_estimators=100`, `max_depth=12`

**XGBoost Regressor**
- Gradient boosting framework
- Sequentially corrects errors of previous trees
- Hyperparameters: `n_estimators=200`, `learning_rate=0.05`, `max_depth=6`

The model with the higher R² on the test set is saved as `best_model.pkl`.

### 3.5 Evaluation Metrics
| Metric | Formula | Interpretation |
|--------|---------|----------------|
| MAE    | mean(|y - ŷ|) | Average absolute error in same units as sales |
| RMSE   | √mean((y - ŷ)²) | Penalises large errors more than MAE |
| R²     | 1 - SS_res/SS_tot | % of variance explained (1.0 = perfect) |

### 3.6 Stock Recommendation Logic
For each product:
- **Reorder Point** = Predicted Daily Demand × Lead Time Days × Safety Factor
- **Recommended Order** = max(0, Reorder Point − Current Stock)
- Status labels: 🟢 Overstocked / ✅ Adequate / 🟡 Low Stock / 🔴 Out of Stock

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      USER INTERFACE                     │
│              Streamlit Dashboard (app.py)               │
└────────────┬────────────────────────────┬───────────────┘
             │                            │
             ▼                            ▼
┌────────────────────┐        ┌───────────────────────┐
│   Data Pipeline    │        │    Prediction Engine  │
│  preprocess.py     │        │   best_model.pkl      │
│  eda.py            │        │   (RF or XGBoost)     │
└────────────┬───────┘        └───────────┬───────────┘
             │                            │
             ▼                            ▼
┌────────────────────┐        ┌───────────────────────┐
│   Raw Data (CSV)   │        │   Stock Advisor       │
│  retail_sales.csv  │        │   stock_advisor.py    │
└────────────────────┘        └───────────────────────┘
                                          │
                                          ▼
                               ┌───────────────────────┐
                               │   Reports / Graphs    │
                               │   reports/*.png       │
                               │   evaluate.py         │
                               └───────────────────────┘
```

---

## 5. Flowchart

```
START
  │
  ▼
[Load CSV Dataset]
  │
  ▼
[Data Cleaning]
  ├─ Parse dates
  ├─ Fill missing values (product median)
  └─ Remove negatives
  │
  ▼
[Feature Engineering]
  ├─ Day, Month, Year, Weekday, Quarter
  ├─ Is_Weekend flag
  └─ Encode Product/Store IDs
  │
  ▼
[EDA – Visualise Patterns]
  ├─ Sales trend
  ├─ Monthly averages
  ├─ Product comparison
  └─ Correlation heatmap
  │
  ▼
[Train/Test Split 80/20]
  │
  ├──────────────────────┐
  ▼                      ▼
[Random Forest]      [XGBoost]
  │                      │
  └──────────┬───────────┘
             ▼
     [Compare R² Scores]
             │
             ▼
     [Save Best Model]
             │
             ▼
  [Generate Result Graphs]
  ├─ Actual vs Predicted
  └─ Monthly Forecast
             │
             ▼
  [Streamlit Dashboard]
  ├─ Upload / View Data
  ├─ Predictions
  ├─ Stock Recommendations
  └─ Download Reports
             │
            END
```

---

## 6. Algorithm

### Random Forest Regression
```
Algorithm: Random Forest Regressor
Input: X_train (features), y_train (sales quantities)

1. For each tree t in [1 … n_estimators]:
   a. Draw a bootstrap sample from training data
   b. At each node, select a random subset of features
   c. Split on the feature that minimises MSE
   d. Grow tree to max_depth or until min_samples_leaf
2. Prediction = average(all tree predictions)
```

### XGBoost Regression
```
Algorithm: Gradient Boosted Trees (XGBoost)
Input: X_train, y_train

1. Initialise F₀(x) = mean(y_train)
2. For each round m in [1 … n_estimators]:
   a. Compute residuals rᵢ = yᵢ − Fₘ₋₁(xᵢ)
   b. Fit a shallow decision tree hₘ(x) on residuals
   c. Update Fₘ(x) = Fₘ₋₁(x) + learning_rate × hₘ(x)
3. Final prediction = Fₙ(x)
```

---

## 7. Folder Structure

```
demand_forecasting/
│
├── app.py                    # Streamlit dashboard (main entry point)
├── train.py                  # Full ML training pipeline
├── requirements.txt          # Python package dependencies
├── README.md                 # This file
│
├── data/
│   ├── generate_dataset.py   # Synthetic data generator
│   └── retail_sales.csv      # Generated dataset (auto-created)
│
├── models/
│   └── best_model.pkl        # Saved trained model (auto-created)
│
├── utils/
│   ├── __init__.py
│   ├── preprocess.py         # Data cleaning & feature engineering
│   ├── eda.py                # EDA plots
│   ├── evaluate.py           # Metrics + result graphs
│   └── stock_advisor.py      # Inventory recommendations
│
├── reports/                  # Auto-generated graphs (auto-created)
│   ├── sales_trend.png
│   ├── monthly_sales.png
│   ├── product_sales.png
│   ├── weekday_sales.png
│   ├── correlation_heatmap.png
│   ├── actual_vs_predicted.png
│   └── monthly_forecast.png
│
└── assets/                   # (optional) Static assets
```

---

## 8. File Explanations

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web dashboard. All 5 pages live here. |
| `train.py` | Orchestrates the full ML pipeline end-to-end. |
| `data/generate_dataset.py` | Creates a realistic synthetic CSV for testing. |
| `utils/preprocess.py` | Data cleaning + feature extraction used everywhere. |
| `utils/eda.py` | Saves 5 EDA charts to the `reports/` folder. |
| `utils/evaluate.py` | Computes MAE/RMSE/R² and saves result graphs. |
| `utils/stock_advisor.py` | Converts predictions to restocking advice. |
| `requirements.txt` | Pin-exact package list for reproducible installs. |

---

## 9. Setup Instructions (VS Code)

### Prerequisites
- Python 3.9 or newer
- pip (comes with Python)
- VS Code with the Python extension

### Step-by-step

**Step 1 – Open the project folder in VS Code**
```
File → Open Folder → select demand_forecasting/
```

**Step 2 – Open the integrated terminal**
```
Terminal → New Terminal   (or Ctrl + `)
```

**Step 3 – (Recommended) Create a virtual environment**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

**Step 4 – Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 5 – Generate the dataset**
```bash
python data/generate_dataset.py
```

**Step 6 – Train the model**
```bash
python train.py
```
This creates `models/best_model.pkl` and saves all graphs to `reports/`.

**Step 7 – Launch the dashboard**
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 10. Conclusion

This project successfully demonstrates an end-to-end AI-powered Demand Forecasting System. Key achievements:

- **Robust data pipeline** handles real-world issues like missing values and encoding of categorical variables.
- **Two ML models** (Random Forest and XGBoost) were trained and automatically compared; the better performer was retained.
- **Interactive dashboard** makes the system accessible to non-technical business users.
- **Stock recommendations** translate numeric predictions into plain-language inventory actions, directly addressing the overstocking/understocking problem.
- The system is modular: each utility file has a single responsibility, making it easy to extend or swap components.

---

## 11. Future Scope

| Enhancement | Description |
|-------------|-------------|
| **LSTM / Transformer** | Deep-learning time-series models for even longer-term patterns |
| **Prophet integration** | Facebook Prophet for automatic seasonality decomposition |
| **External features** | Add weather, promotions, holidays as input features |
| **Real database** | Connect to a live SQL/NoSQL database instead of CSV |
| **Automated retraining** | Retrain the model weekly with fresh sales data |
| **REST API** | Wrap the model in a FastAPI endpoint for system integration |
| **Multi-step forecasting** | Predict demand for the next 7/30/90 days at once |
| **Anomaly detection** | Flag unusual spikes/drops in demand automatically |
| **Cost-aware recommendations** | Factor in unit cost, holding cost, and shortage penalty |
| **Cloud deployment** | Deploy on AWS/GCP/Azure for production use |

---

*Prepared for AI Foundations Course – First Year Engineering*
#   D e m a n d _ F o r e c a s t i n g  
 