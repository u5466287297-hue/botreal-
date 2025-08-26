from flask import Flask, render_template, jsonify, request
import yfinance as yf
import pandas as pd
import datetime

app = Flask(__name__)

# ===================== Индикатори =====================
def compute_indicators(data):
    data["EMA5"] = data["Close"].ewm(span=5, adjust=False).mean()
    data["EMA20"] = data["Close"].ewm(span=20, adjust=False).mean()
    data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()

    delta = data["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    data["RSI"] = 100 - (100 / (1 + rs))

    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    high_low = data["High"] - data["Low"]
    high_close = (data["High"] - data["Close"].shift()).abs()
    low_close = (data["Low"] - data["Close"].shift()).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    tr = ranges.max(axis=1)
    data["ATR"] = tr.rolling(14).mean()

    sma20 = data["Close"].rolling(20).mean()
    std20 = data["Close"].rolling(20).std()
    data["BB_Upper"] = sma20 + (2 * std20)
    data["BB_Lower"] = sma20 - (2 * std20)

    low14 = data["Low"].rolling(14).min()
    high14 = data["High"].rolling(14).max()
    data["Stoch_K"] = ((data["Close"] - low14) / (high14 - low14)) * 100
    data["Stoch_D"] = data["Stoch_K"].rolling(3).mean()

    data["Vol_SMA20"] = data["Volume"].rolling(20).mean()

    plus_dm = data["High"].diff()
    minus_dm = data["Low"].diff().abs()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    tr1 = data["High"] - data["Low"]
    tr2 = (data["High"] - data["Close"].shift()).abs()
    tr3 = (data["Low"] - data["Close"].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr14)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr14)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    data["ADX"] = dx.rolling(14).mean()

    return data

# ===================== Настройки =====================
ASSETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "AUD/USD": "AUDUSD=X"
}

current_asset = "EUR/USD"
last_signal = None
signal_history = []
win_count = 0
loss_count = 0

# ===================== Логика =====================
def generate_single_signal(data):
    ema5 = data["EMA5"].iloc[-1]
    ema20 = data["EMA20"].iloc[-1]
    ema200 = data["EMA200"].iloc[-1]
    rsi = data["RSI"].iloc[-1]
    macd = data["MACD"].iloc[-1]
    signal_line = data["MACD_Signal"].iloc[-1]
    atr = data["ATR"].iloc[-1]
    close = data["Close"].iloc[-1]
    bb_upper = data["BB_Upper"].iloc[-1]
    bb_lower = data["BB_Lower"].iloc[-1]
    stoch_k = data["Stoch_K"].iloc[-1]
    stoch_d = data["Stoch_D"].iloc[-1]
    vol = data["Volume"].iloc[-1]
    vol_sma = data["Vol_SMA20"].iloc[-1]
    adx = data["ADX"].iloc[-1]

    if adx > 25:
        rsi_buy, rsi_sell = 60, 40
        stoch_buy, stoch_sell = 60, 40
    else:
        rsi_buy, rsi_sell = 55, 45
        stoch_buy, stoch_sell = 50, 50

    if (
        ema5 > ema20 and close > ema200 and
        rsi > rsi_buy and
        macd > signal_line and
        stoch_k > stoch_buy and stoch_d > stoch_buy and
        close > bb_lower and
        vol > vol_sma and
        atr > 0 and
        adx > 20
    ):
        return "BUY"

    elif (
        ema5 < ema20 and close < ema200 and
        rsi < rsi_sell and
        macd < signal_line and
        stoch_k < stoch_sell and stoch_d < stoch_sell and
        close < bb_upper and
        vol > vol_sma and
        atr > 0 and
        adx > 20
    ):
        return "SELL"

    return None

def get_signal(symbol):
    global win_count, loss_count, last_signal

    data_1m = yf.download(symbol, interval="1m", period="1d")
    if len(data_1m) < 30:
        return None, data_1m
    data_1m = compute_indicators(data_1m)

    data_5m = yf.download(symbol, interval="5m", period="5d")
    if len(data_5m) < 30:
        return None, data_1m
    data_5m = compute_indicators(data_5m)

    signal_1m = generate_single_signal(data_1m)
    signal_5m = generate_single_signal(data_5m)

    if signal_1m and signal_1m == signal_5m:
        return signal_1m, data_1m
    return None, data_1m

# ===================== API =====================
@app.route("/api/signal")
def api_signal():
    global last_signal, signal_history, win_count, loss_count, current_asset
    asset = request.args.get("asset", current_asset)
    current_asset = asset

    signal, data = get_signal(ASSETS[asset])

    if signal and signal != last_signal:
        if last_signal is not None:
            last_close = data["Close"].iloc[-2]
            new_close = data["Close"].iloc[-1]
            if last_signal == "BUY" and new_close > last_close:
                win_count += 1
            elif last_signal == "SELL" and new_close < last_close:
                win_count += 1
            else:
                loss_count += 1
        last_signal = signal
        signal_history.insert(0, f"{datetime.datetime.now().strftime('%H:%M:%S')} - {signal}")

    total = win_count + loss_count
    accuracy = (win_count / total * 100) if total > 0 else 0

    return jsonify({
        "asset": asset,
        "signal": signal if signal else "NONE",
        "history": signal_history[:10],
        "stats": {
            "win": win_count,
            "loss": loss_count,
            "accuracy": f"{accuracy:.2f}%"
        },
    })

# ===================== UI =====================
@app.route("/")
def dashboard():
    return render_template("index.html", assets=list(ASSETS.keys()))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
