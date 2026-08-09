import streamlit as st
import pickle, torch, numpy as np, pandas as pd
import torch.nn as nn
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")

# --- css ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0a0a23, #1a1a3e, #0d0d2b); }
    .main-title {
        font-family: 'Inter', sans-serif; font-size: 2.8rem; font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.3rem;
    }
    .subtitle {
        font-family: 'Inter', sans-serif; font-size: 1rem; color: #a0a0c0;
        text-align: center; margin-bottom: 1.5rem;
    }
    .stat-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .stat-value { font-size: 1.4rem; font-weight: 700; color: #00d2ff; }
    .stat-label { font-size: 0.8rem; color: #a0a0c0; margin-top: 0.2rem; }
    .pred-box {
        padding: 1.5rem; border-radius: 16px; text-align: center; margin-top: 1rem;
        background: linear-gradient(135deg, rgba(123,47,247,0.15), rgba(0,210,255,0.05));
        border: 2px solid rgba(123,47,247,0.4);
    }
    .pred-value { font-size: 2rem; font-weight: 700; color: #7b2ff7; }
    .pred-label { font-size: 0.9rem; color: #a0a0c0; margin-top: 0.3rem; }
    div.stButton > button {
        background: linear-gradient(90deg, #7b2ff7, #00d2ff); color: white;
        border: none; border-radius: 12px; padding: 0.7rem 2rem;
        font-weight: 600; font-size: 1rem; width: 100%; transition: all 0.3s;
    }
    div.stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(123,47,247,0.4);
    }
    footer { display: none; } #MainMenu { display: none; }
</style>
""", unsafe_allow_html=True)

# --- model ---
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = StockLSTM()
model.load_state_dict(torch.load('stock_model.pth', map_location=torch.device('cpu')))
model.eval()

stocks = {'AAPL': 'Apple', 'GOOGL': 'Google', 'MSFT': 'Microsoft', 'AMZN': 'Amazon', 'TSLA': 'Tesla'}

def fetch_and_predict(stock, days=7):
    # fetch live data
    hist = yf.download(stock, period='1y')
    close = hist['Close'].values.flatten()

    # scale this stock
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close.reshape(-1,1)).flatten()

    # last 60 days
    last_60 = scaled[-60:].tolist()

    # predict
    preds = []
    seq = last_60.copy()
    for _ in range(days):
        x = torch.tensor([seq[-60:]], dtype=torch.float32).unsqueeze(-1)
        with torch.no_grad():
            p = model(x).item()
        preds.append(p)
        seq.append(p)

    pred_prices = scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()
    return hist, pred_prices, close[-1]

# --- ui ---
st.markdown('<p class="main-title">Stock Price Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Powered by LSTM &mdash; PyTorch</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

pred_prices = None
current_price = None

with col1:
    stock = st.selectbox('Stock', list(stocks.keys()), format_func=lambda x: f"{x} - {stocks[x]}")
    days = st.slider('Predict days ahead', 1, 30, 7)

    if st.button('Predict'):
        with st.spinner('Fetching data & predicting...'):
            hist, pred_prices, current_price = fetch_and_predict(stock, days)

            change = pred_prices[-1] - current_price
            pct = (change / current_price) * 100

            st.markdown(f'''
            <div class="pred-box">
                <div class="pred-label">Predicted price after {days} days</div>
                <div class="pred-value">${pred_prices[-1]:.2f}</div>
                <div style="color: {'#00d28c' if change >= 0 else '#ff4b4b'}; font-size:1rem; margin-top:0.5rem;">
                    {'+' if change >= 0 else ''}{change:.2f} ({'+' if pct >= 0 else ''}{pct:.1f}%)
                </div>
            </div>
            ''', unsafe_allow_html=True)

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f'<div class="stat-card"><div class="stat-value">${current_price:.2f}</div><div class="stat-label">Current</div></div>', unsafe_allow_html=True)
            with mc2:
                st.markdown(f'<div class="stat-card"><div class="stat-value">${pred_prices[-1]:.2f}</div><div class="stat-label">Predicted</div></div>', unsafe_allow_html=True)
            with mc3:
                st.markdown(f'<div class="stat-card"><div class="stat-value">{days}</div><div class="stat-label">Days Ahead</div></div>', unsafe_allow_html=True)

with col2:
    if pred_prices is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], name='Actual', line=dict(color='#7b2ff7', width=2)))
        future_dates = [hist.index[-1] + timedelta(days=i+1) for i in range(len(pred_prices))]
        fig.add_trace(go.Scatter(x=future_dates, y=pred_prices, name='Predicted', line=dict(color='#00d2ff', width=2, dash='dash')))
        fig.update_layout(template='plotly_dark', height=450, margin=dict(l=20, r=20, t=30, b=20),
                         paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info('Select a stock and click Predict')