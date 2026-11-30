# MarketLens — Stock Price Predictor

A Streamlit dashboard that downloads historical adjusted closing prices, trains a Linear Regression model using five lagged prices, evaluates it on a chronological hold-out set, and produces an illustrative short-term projection.

## Features
- Ticker search (US and `.NS` examples for NSE-listed symbols)
- Historical price chart
- Linear Regression with lag features
- Time-ordered 80/20 train/test split
- MAE, RMSE and R² evaluation metrics
- Forecast table and CSV download
- Responsive dark dashboard

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Data is fetched from Yahoo Finance through `yfinance`, so an internet connection is required. If a ticker has insufficient history, choose another symbol or a longer period.

## Model overview
For each trading day, the features are the previous five closing prices. The model predicts the current close. Data is split chronologically (first 80% train, final 20% test) to avoid randomly mixing future observations into training.

## Important note
This is an educational machine-learning project, not investment advice. The model is intentionally simple and does not include company fundamentals, news, macroeconomic events, or market shocks.
