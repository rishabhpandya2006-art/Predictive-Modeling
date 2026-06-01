# Data Cleaning & Visualization Project

This project demonstrates a complete data cleaning and visualization workflow using a raw sales dataset with missing values, duplicates, inconsistent categories, invalid dates, and outliers.

## What It Does

- Loads raw CSV data from `data/raw/sales_raw.csv`
- Standardizes column names and text fields
- Handles missing values
- Removes duplicate rows
- Detects and treats outliers
- Creates cleaned data in `data/processed/sales_cleaned.csv`
- Exports summary tables to `reports/summary_metrics.csv`
- Generates dashboard-style visual reports in `reports/figures/`
- Trains classification models to predict high-value orders
- Visualizes model performance with confusion matrices and ROC curves

## Project Structure

```text
.
├── data/
│   ├── raw/
│   │   └── sales_raw.csv
│   └── processed/
├── reports/
│   └── figures/
├── src/
│   ├── clean_visualize.py
│   └── train_model.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/clean_visualize.py
```

Train and evaluate prediction models:

```bash
python src/train_model.py
```

After running, check:

- `data/processed/sales_cleaned.csv`
- `reports/summary_metrics.csv`
- `reports/figures/dashboard.png`
- `reports/figures/revenue_by_region.png`
- `reports/figures/monthly_revenue_trend.png`
- `reports/model/model_metrics.csv`
- `reports/model/model_predictions.csv`
- `reports/figures/model_roc_curves.png`
- `reports/figures/*_confusion_matrix.png`

## Key Insights Produced

The script prints and exports:

- Total revenue
- Average order value
- Revenue by region
- Revenue by category
- Monthly revenue trend
- Top products by revenue
- Cleaning report with row counts and issue handling

## Prediction Model

The modeling script predicts whether an order is a high-value order. The target is created from the cleaned data by marking orders with net revenue greater than or equal to the median as `high_value_order = 1`.

Models included:

- Logistic Regression
- Decision Tree
- Random Forest

Evaluation outputs:

- Accuracy
- Precision
- Recall
- F1 score
- ROC AUC
- Confusion matrices
- ROC curve comparison
- Feature importance for tree-based models
