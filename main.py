from fastapi import FastAPI, Query
import yfinance as yf
import numpy as np
from datetime import timedelta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import io, base64

app = FastAPI(title="📈 Stock Price Prediction API", description="LSTM-based Stock Forecasting")

# ----- Nifty 50 stock mapping (friendly name -> Yahoo Finance ticker) -----
STOCK_MAPPING = {
    "reliance": "RELIANCE.NS",
    "hdfc bank": "HDFCBANK.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "tcs": "TCS.NS",
    "icici bank": "ICICIBANK.NS",
    "state bank of india": "SBIN.NS",
    "infosys": "INFY.NS",
    "hdfc life": "HDFCLIFE.NS",
    "kotak mahindra bank": "KOTAKBANK.NS",
    "titan": "TITAN.NS",
    "jsw steel": "JSWSTEEL.NS",
    "apollo hospitals": "APOLLOHOSP.NS",
    "asian paints": "ASIANPAINT.NS",
    "bajaj auto": "BAJAJ-AUTO.NS",
    "dr. reddy's laboratories": "DRREDDY.NS",
    "cipla": "CIPLA.NS",
    "coal india": "COALINDIA.NS",
    "eicher motors": "EICHERMOT.NS",
    "grasim industries": "GRASIM.NS",
    "hcltech": "HCLTECH.NS",
    "hero motocorp": "HEROMOTOCO.NS",
    "hindalco industries": "HINDALCO.NS",
    "itc": "ITC.NS",
    "icici lombard": "ICICIGI.NS",
    "indusind bank": "INDUSINDBK.NS",
    "lupin": "LUPIN.NS",
    "mahindra & mahindra": "M&M.NS",
    "marico": "MARICO.NS",
    "nestlé india": "NESTLEIND.NS",
    "ntpc": "NTPC.NS",
    "ongc": "ONGC.NS",
    "power grid corporation": "POWERGRID.NS",
    "sbi life insurance": "SBILIFE.NS",
    "sun pharma": "SUNPHARMA.NS",
    "tata consumer products": "TATACONSUM.NS",
    "tata motors": "TATAMOTORS.NS",
    "tata steel": "TATASTEEL.NS",
    "tech mahindra": "TECHM.NS",
    "ultratech cement": "ULTRACEMCO.NS",
    "wipro": "WIPRO.NS"
}

# ----- Helper function to create sequences -----
def create_sequences(data, window_size=60):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

# ----- Prediction Endpoint -----
@app.get("/predict")
def predict_stock(stock: str = Query(..., description="Stock name or ticker (e.g. RELIANCE, TCS, BHARTIARTL)")):
    try:
        # Normalize mapping keys: remove spaces and lowercase
        NORMALIZED_STOCK_MAP = {k.replace(" ", "").lower(): v for k, v in STOCK_MAPPING.items()}

        # Normalize user input
        stock_key = stock.replace(" ", "").lower()

        if stock_key in NORMALIZED_STOCK_MAP:
            ticker = NORMALIZED_STOCK_MAP[stock_key]
        else:
            return {"error": f"Stock '{stock}' not found in Nifty 50 list."}


        # Step 1: Fetch stock data
        data = yf.download(ticker, start="2015-01-01")
        if data.empty:
            return {"error": f"No data available for {ticker}."}

        close_prices = data["Close"].values.reshape(-1, 1)

        # Step 2: Normalize data
        scaler = MinMaxScaler()
        scaled_prices = scaler.fit_transform(close_prices)

        # Step 3: Create sequences
        window_size = 60
        X, y = create_sequences(scaled_prices, window_size)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        # Step 4: Train-test split
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Step 5: Build & train LSTM model
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
        model.add(LSTM(units=50))
        model.add(Dense(1))
        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

        # Step 6: Predict next 30 days
        future_predictions = []
        last_sequence = scaled_prices[-window_size:]
        for _ in range(30):
            input_seq = last_sequence.reshape(1, window_size, 1)
            next_price = model.predict(input_seq, verbose=0)[0][0]
            future_predictions.append(next_price)
            last_sequence = np.append(last_sequence[1:], next_price)

        future_prices = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

        # Generate future dates
        last_date = data.index[-1]
        future_dates = [last_date + timedelta(days=i + 1) for i in range(30)]

        # Step 7: Trend Analysis
        first_price = future_prices[0][0]
        last_price = future_prices[-1][0]
        pct_change = (last_price - first_price) / first_price * 100
        if pct_change > 1:
            trend = "Uptrend 📈"
        elif pct_change < -1:
            trend = "Downtrend 📉"
        else:
            trend = "Sideways / Consolidation ↔️"

        # Step 8: Plot last 100 days + future 30 days
        plt.figure(figsize=(12, 6))
        plt.plot(data.index[-100:], close_prices[-100:], label="Last 100 Days")
        plt.plot(future_dates, future_prices, label="Next 30 Days Prediction", color="green")
        plt.title(f"{ticker} - Next 30 Days Forecast ({trend})")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.gcf().autofmt_xdate()

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        plt.close()

        return {
            "stock": ticker,
            "trend": trend,
            "future_dates": [str(d.date()) for d in future_dates],
            "plot_base64": img_base64
        }

    except Exception as e:
        return {"error": str(e)}