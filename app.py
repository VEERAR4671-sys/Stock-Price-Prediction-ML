import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import date, timedelta

st.set_page_config(page_title="MarketLens | Stock Predictor", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#081426 0%,#10243d 55%,#0b1728 100%); color:#edf4ff;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2rem; max-width:1250px;}
.hero {padding:28px 32px;border:1px solid #294563;border-radius:22px;background:linear-gradient(120deg,#142d49,#10243a);margin-bottom:22px;}
.hero h1 {font-size:2.45rem;color:#f5f9ff;margin:0;}
.hero p {color:#a9bfd6;font-size:1rem;margin:8px 0 0;}
.metric {background:#122943;border:1px solid #294563;padding:18px;border-radius:16px;}
.small-note {color:#a9bfd6;font-size:.85rem;}
div[data-testid="stMetric"] {background:#122943;border:1px solid #294563;padding:15px;border-radius:15px;}
div[data-testid="stMetricLabel"] p {color:#a9bfd6;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📈 MarketLens</h1><p>Explore historical market data, evaluate a simple machine-learning model, and view an educational price projection.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Model settings")
    ticker = st.text_input("Stock ticker", "AAPL").strip().upper()
    period = st.selectbox("Historical period", ["1y", "2y", "5y", "10y"], index=1)
    horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
    st.caption("Examples: AAPL, MSFT, GOOGL, TSLA, RELIANCE.NS, TCS.NS")
    run = st.button("Run analysis", type="primary", use_container_width=True)

if not run:
    st.info("Choose a ticker and click **Run analysis** to load data and train the model.")
    st.markdown("### What this project demonstrates")
    c1,c2,c3 = st.columns(3)
    c1.markdown("**Historical data**\\n\\nFetches daily prices from Yahoo Finance.")
    c2.markdown("**Machine learning**\\n\\nUses lagged closing prices in a Linear Regression model.")
    c3.markdown("**Model evaluation**\\n\\nReports test-set errors and plots actual vs predicted values.")
    st.stop()

@st.cache_data(ttl=900, show_spinner=False)
def load_data(symbol, years):
    frame = yf.download(symbol, period=years, interval="1d", auto_adjust=True, progress=False)
    if frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.reset_index()
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame = frame.rename(columns={date_col:"Date"})
    return frame[["Date","Close"]].dropna()

with st.spinner(f"Loading {ticker} data and training the model..."):
    try:
        data = load_data(ticker, period)
    except Exception as exc:
        st.error(f"Could not retrieve market data: {exc}")
        st.stop()

if data.empty or len(data) < 45:
    st.error("No usable data was returned. Check the ticker symbol or try another period.")
    st.stop()

data = data.sort_values("Date").reset_index(drop=True)
for lag in range(1,6):
    data[f"lag_{lag}"] = data["Close"].shift(lag)
model_data = data.dropna().reset_index(drop=True)
features = [f"lag_{i}" for i in range(1,6)]
X, y = model_data[features], model_data["Close"]
split = int(len(model_data)*0.8)
if split < 10 or len(model_data)-split < 5:
    st.error("Not enough observations for a reliable train/test split.")
    st.stop()

model = LinearRegression()
model.fit(X.iloc[:split], y.iloc[:split])
pred = model.predict(X.iloc[split:])
actual = y.iloc[split:]
mae = mean_absolute_error(actual,pred)
rmse = np.sqrt(mean_squared_error(actual,pred))
r2 = r2_score(actual,pred)

latest = float(data["Close"].iloc[-1])
future_values = []
window = [float(v) for v in data["Close"].tail(5).tolist()][::-1]
for _ in range(horizon):
    next_price = float(model.predict(pd.DataFrame([window], columns=features))[0])
    future_values.append(next_price)
    window = [next_price] + window[:4]
future_dates = pd.bdate_range(pd.to_datetime(data["Date"].iloc[-1]) + pd.Timedelta(days=1), periods=horizon)

m1,m2,m3,m4 = st.columns(4)
m1.metric("Latest close", f"{latest:,.2f}")
m2.metric("Test MAE", f"{mae:,.2f}")
m3.metric("Test RMSE", f"{rmse:,.2f}")
m4.metric("Test R²", f"{r2:.3f}")

left,right = st.columns([1.7,1])
with left:
    st.subheader("📊 Historical closing price")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["Date"], y=data["Close"], name="Actual close", line=dict(color="#54d6b5",width=2)))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,25,43,.7)",
                      margin=dict(l=10,r=10,t=20,b=10), xaxis_title="Date", yaxis_title="Adjusted close",
                      legend=dict(orientation="h",y=1.1))
    st.plotly_chart(fig,use_container_width=True)
with right:
    st.subheader("🧪 Test-set performance")
    test_fig = go.Figure()
    test_fig.add_trace(go.Scatter(x=model_data["Date"].iloc[split:],y=actual,name="Actual",line=dict(color="#54d6b5")))
    test_fig.add_trace(go.Scatter(x=model_data["Date"].iloc[split:],y=pred,name="Predicted",line=dict(color="#ffbd69",dash="dash")))
    test_fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(10,25,43,.7)",
                           margin=dict(l=5,r=5,t=20,b=5),height=350)
    st.plotly_chart(test_fig,use_container_width=True)

st.subheader(f"🔮 Illustrative {horizon}-business-day projection")
forecast = pd.DataFrame({"Date":future_dates, "Predicted close":future_values})
f1,f2 = st.columns([1.3,1])
with f1:
    combined = go.Figure()
    recent = data.tail(60)
    combined.add_trace(go.Scatter(x=recent["Date"],y=recent["Close"],name="Recent actual",line=dict(color="#54d6b5",width=2)))
    combined.add_trace(go.Scatter(x=forecast["Date"],y=forecast["Predicted close"],name="Model projection",line=dict(color="#ffbd69",width=2,dash="dot")))
    combined.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(10,25,43,.7)",
                           margin=dict(l=10,r=10,t=20,b=10),yaxis_title="Price")
    st.plotly_chart(combined,use_container_width=True)
with f2:
    st.dataframe(forecast.style.format({"Predicted close":"{:,.2f}"}),use_container_width=True,hide_index=True)
    csv = forecast.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download forecast CSV",csv,file_name=f"{ticker.lower()}_forecast.csv",mime="text/csv")

st.markdown("---")
st.markdown("**How it works:** the model learns from the previous five closing prices (lag features). The earliest 80% of observations are used for training and the latest 20% for testing, preserving time order.")
st.warning("Educational demonstration only — not investment advice. Stock prices are uncertain; this simple model does not account for news, fundamentals, market shocks, or trading costs. Forecasts are not guaranteed.")
