# Stock Price Predictor

A Streamlit app that forecasts a stock's closing price for the next 1–30 days using an **LSTM** model in **PyTorch**, with interactive Plotly charts.

## Model & data

- **Architecture:** 2-layer LSTM (`StockLSTM`), input size 1 (closing price), hidden size 64, dropout 0.2
- **Data:** live historical prices fetched with `yfinance` (past 1 year for the selected ticker)
- **Preprocessing:** MinMax scaling of closing prices before inference, inverse-transformed for display
- Trained weights are loaded from `stock_model.pth`

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Select a stock, choose the forecast horizon, and the app plots historical prices with the predicted path.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, data fetching, LSTM definition and inference |
| `stock_model.pth` | Trained model weights |
| `scaler.pkl` / `last_60.pkl` | Saved scaler / recent-window artefacts |
| `requirements.txt` | Python dependencies |

## Limitations & next steps

- **This is an educational project, not financial advice.** Stock prices are noisy and largely unpredictable; forecasts should not be used for trading decisions.
- Backtest metrics (RMSE/MAE versus a naive baseline, walk-forward evaluation, training tickers/period) are not yet included in this repository. Publishing an honest backtest is the next step before drawing any conclusions about accuracy.
- Planned: training code, baseline comparison, and prediction intervals instead of point forecasts.

## Author

Ayush Kumar Jha — BS Computer Science & Data Analytics, IIT Patna (Class of 2028).
