# AI-Based Demand Forecasting System

An end-to-end machine learning project that predicts retail product demand and helps businesses make smarter inventory decisions.

## Project Overview

Retail businesses face challenges with overstocking and understocking. This project uses machine learning to forecast future product demand based on historical sales data.

It includes data preprocessing, exploratory data analysis, model training, performance evaluation, an interactive Streamlit dashboard, and stock recommendations.

## Key Features

- Synthetic retail sales dataset generation.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Date-based feature engineering.
- Random Forest and XGBoost model training.
- Model comparison using MAE, RMSE, and R².
- Automatic selection of the best-performing model.
- Interactive Streamlit dashboard.
- Inventory and stock recommendations.
- Downloadable analysis reports.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Machine Learning Models

| Model | Purpose |
|---|---|
| Random Forest Regressor | Demand prediction |
| XGBoost Regressor | Demand prediction |

The models are compared using MAE, RMSE, and R².

## Dataset

The project generates synthetic retail sales data covering:
- 3 years (2022–2024)
- 10 products
- 5 stores
- Daily sales records

## Project Structure

```text
demand_forecasting/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/
│   └── generate_dataset.py
├── models/
├── utils/
│   ├── preprocess.py
│   ├── eda.py
│   ├── evaluate.py
│   └── stock_advisor.py
├── reports/
└── assets/
```

## Installation and Execution

1. Clone the repository:

```bash
git clone https://github.com/gammaabcd31-source/Demand_Forecasting.git
```

2. Open the project folder:

```bash
cd Demand_Forecasting
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate it on Windows:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Generate the dataset:

```bash
python data/generate_dataset.py
```

7. Train the models:

```bash
python train.py
```

8. Launch the dashboard:

```bash
streamlit run app.py
```

## Stock Recommendation System

The system calculates reorder points using predicted demand, lead time, and a safety factor to help businesses make inventory decisions.

## Future Enhancements

- LSTM and Transformer forecasting models.
- Weather and promotional data integration.
- Automated model retraining.
- REST API integration.
- Cloud deployment.

## Project Information

**Course:** AI Foundations

**Project:** AI-Based Demand Forecasting System

**Author:** Raghavendra M
