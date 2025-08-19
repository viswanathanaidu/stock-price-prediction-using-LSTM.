# 📈 Stock Price Prediction API

This project is a **FastAPI-based stock price prediction API** that uses **LSTM (Long Short-Term Memory) neural networks** to forecast stock prices for **Nifty 50 companies**.  

---

## Features
- Predict the next 30 days of stock prices for Nifty 50 companies.
- Identify the **trend**: Uptrend, Downtrend, or Sideways/Consolidation.
- Case-insensitive and space-insensitive stock name input.
- Returns a **plot** (as base64) of the last 100 days and predicted 30 days.

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/stock-prediction.git
cd stock-prediction
