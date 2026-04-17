import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="AI Stock Analyzer", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }

    h1, h2, h3 {
        color: #00ffcc;
    }

    .stMetric {
        background-color: #1b1f2a;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 AI Stock / ETF Trading Dashboard")
st.write("LSTM-based stock signal generator using historical market data")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("⚙️ Controls")

ticker = st.sidebar.selectbox(
    "Select Ticker",
    ["AAPL", "MSFT", "TSLA", "GOOGL", "AMZN", "NFLX", "SPY", "QQQ", "DIA", "GLD"],
)

years = st.sidebar.selectbox("Historical Period (Years)", [1, 2, 5], index=1)
window = st.sidebar.slider("Lookback Window", 10, 60, 30)
future_days = st.sidebar.slider("Forecast Horizon (Days)", 1, 15, 5)
threshold = st.sidebar.slider("BUY Threshold %", 1, 10, 3)

lstm1_units = st.sidebar.slider("LSTM Layer 1 Units", 16, 128, 64, step=16)
lstm2_units = st.sidebar.slider("LSTM Layer 2 Units", 16, 128, 32, step=16)
dropout_rate = st.sidebar.slider("Dropout Rate", 0.10, 0.50, 0.20, step=0.05)

run = st.sidebar.button("🚀 Run Analysis")

# --------------------------------------------------
# DATA FUNCTIONS
# --------------------------------------------------
def load_data(symbol, years_back):
    end_date = datetime.datetime.now()
    start_date = end_date - datetime.timedelta(days=365 * years_back)

    df = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=False,
        group_by="column",
    )

    if df.empty:
        return df

    # Fix yfinance MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        cleaned_columns = []
        for col in df.columns:
            if isinstance(col, tuple):
                cleaned_columns.append(col[0])
            else:
                cleaned_columns.append(col)
        df.columns = cleaned_columns

    # Remove duplicate columns that sometimes appear
    df = df.loc[:, ~df.columns.duplicated()]

    # Ensure required columns exist only once
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[required_cols]

    df = df.reset_index()

    return df

    # yfinance sometimes returns MultiIndex columns like:
    # ('Close', 'AAPL'), ('Open', 'AAPL')
    # That causes df['Close'] to return a DataFrame instead of a Series.
    # Force every column to become a single string.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Remove duplicate columns if they still exist
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    df = df.reset_index()

    return df


def engineer_features(df):
    df = df.copy()

    # Force columns to Series instead of DataFrames
    open_price = df["Open"]
    high_price = df["High"]
    low_price = df["Low"]
    close_price = df["Close"]
    volume_data = df["Volume"]

    if isinstance(open_price, pd.DataFrame):
        open_price = open_price.iloc[:, 0]
    if isinstance(high_price, pd.DataFrame):
        high_price = high_price.iloc[:, 0]
    if isinstance(low_price, pd.DataFrame):
        low_price = low_price.iloc[:, 0]
    if isinstance(close_price, pd.DataFrame):
        close_price = close_price.iloc[:, 0]
    if isinstance(volume_data, pd.DataFrame):
        volume_data = volume_data.iloc[:, 0]

    # Candlestick features
    df["Body_Size"] = (close_price - open_price).abs()

    price_range = high_price - low_price
    # Never use df["High"] or df["Low"] directly here because they may still be DataFrames.
    # Use the cleaned Series variables created above.
    price_range = high_price - low_price
    df["Body_Ratio"] = df["Body_Size"] / (price_range + 1e-9)

    df["Upper_Shadow"] = high_price - pd.concat([open_price, close_price], axis=1).max(axis=1)
    df["Lower_Shadow"] = pd.concat([open_price, close_price], axis=1).min(axis=1) - low_price
    df["Direction"] = np.where(close_price > open_price, 1, 0)

    # Returns
    df["Return_1d"] = close_price.pct_change(1)
    df["Return_5d"] = close_price.pct_change(5)
    df["Return_10d"] = close_price.pct_change(10)

    # Moving averages
    sma20 = close_price.rolling(20).mean()
    sma50 = close_price.rolling(50).mean()

    df["SMA20"] = sma20
    df["SMA50"] = sma50

    df["Price_vs_SMA20"] = close_price / (sma20 + 1e-9)
    df["Price_vs_SMA50"] = close_price / (sma50 + 1e-9)

    # MACD
    ema12 = close_price.ewm(span=12, adjust=False).mean()
    ema26 = close_price.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Volatility
    df["Volatility"] = df["Return_1d"].rolling(20).std()

    # Volume ratio
    volume_avg = volume_data.rolling(20).mean()
    df["Volume_Ratio"] = volume_data / (volume_avg + 1e-9)

    # RSI
    delta = close_price.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / (avg_loss + 1e-9)
    df["RSI"] = (100 - (100 / (1 + rs))) / 100

    df = df.dropna().reset_index(drop=True)

    return df


def create_labels(df, future_days_value, threshold_value):
    df = df.copy()

    df["Future_Close"] = df["Close"].shift(-future_days_value)

    df["Target"] = (
        df["Future_Close"] > df["Close"] * (1 + threshold_value / 100)
    ).astype(int)

    df = df.dropna().reset_index(drop=True)

    return df


def create_sequences(features, targets, dates, closes, lookback):
    X, y, seq_dates, seq_closes = [], [], [], []

    for i in range(lookback, len(features)):
        X.append(features[i - lookback:i])
        y.append(targets[i])
        seq_dates.append(dates.iloc[i])
        seq_closes.append(closes.iloc[i])

    return (
        np.array(X),
        np.array(y),
        np.array(seq_dates),
        np.array(seq_closes),
    )


# --------------------------------------------------
# MAIN APP
# --------------------------------------------------
if run:
    with st.spinner("Downloading data and training model..."):

        df = load_data(ticker, years)

        if df.empty:
            st.error("No data found for the selected ticker.")
            st.stop()

        df = engineer_features(df)
        df = create_labels(df, future_days, threshold)

        feature_cols = [
            "Body_Size",
            "Body_Ratio",
            "Upper_Shadow",
            "Lower_Shadow",
            "Direction",
            "Return_1d",
            "Return_5d",
            "Return_10d",
            "Price_vs_SMA20",
            "Price_vs_SMA50",
            "MACD",
            "MACD_Signal",
            "Volatility",
            "Volume_Ratio",
            "RSI",
        ]

        # --------------------------------------------------
        # PRICE CHART
        # --------------------------------------------------
        st.subheader("📈 Price Chart")

        fig = go.Figure()

        fig.add_trace(
            go.Candlestick(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA20"],
                mode="lines",
                name="SMA20",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA50"],
                mode="lines",
                name="SMA50",
            )
        )

        fig.update_layout(height=600, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

        # --------------------------------------------------
        # SPLIT DATA
        # --------------------------------------------------
        X_raw = df[feature_cols].values
        y_raw = df["Target"].values
        dates = df["Date"]
        closes = df["Close"]

        train_end = int(len(df) * 0.80)
        val_end = int(len(df) * 0.90)

        X_train_raw = X_raw[:train_end]
        X_val_raw = X_raw[train_end:val_end]
        X_test_raw = X_raw[val_end:]

        y_train_raw = y_raw[:train_end]
        y_val_raw = y_raw[train_end:val_end]
        y_test_raw = y_raw[val_end:]

        date_train = dates[:train_end]
        date_val = dates[train_end:val_end]
        date_test = dates[val_end:]

        close_train = closes[:train_end]
        close_val = closes[train_end:val_end]
        close_test = closes[val_end:]

        st.subheader("📊 Dataset Split")
        c1, c2, c3 = st.columns(3)
        c1.metric("Training Rows", len(X_train_raw))
        c2.metric("Validation Rows", len(X_val_raw))
        c3.metric("Testing Rows", len(X_test_raw))

        # --------------------------------------------------
        # FEATURE TABLE
        # --------------------------------------------------
        with st.expander("📋 Show Feature Table"):
            st.dataframe(df[["Date"] + feature_cols + ["Target"]].tail(30))

        # --------------------------------------------------
        # SCALING
        # --------------------------------------------------
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_val_scaled = scaler.transform(X_val_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        # --------------------------------------------------
        # CREATE LSTM SEQUENCES
        # --------------------------------------------------
        X_train, y_train, _, _ = create_sequences(
            X_train_scaled,
            y_train_raw,
            date_train,
            close_train,
            window,
        )

        X_val, y_val, _, _ = create_sequences(
            X_val_scaled,
            y_val_raw,
            date_val,
            close_val,
            window,
        )

        X_test, y_test, test_dates, test_closes = create_sequences(
            X_test_scaled,
            y_test_raw,
            date_test,
            close_test,
            window,
        )

        if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
            st.error(
                "Not enough data for the selected settings. Either reduce the lookback window or increase the historical period."
            )
            st.stop()

        # --------------------------------------------------
        # BUILD MODEL
        # --------------------------------------------------
        model = Sequential()
        model.add(
            LSTM(
                lstm1_units,
                return_sequences=True,
                input_shape=(X_train.shape[1], X_train.shape[2]),
            )
        )
        model.add(Dropout(dropout_rate))

        model.add(LSTM(lstm2_units))
        model.add(Dropout(dropout_rate))

        model.add(Dense(32, activation="relu"))
        model.add(Dense(1, activation="sigmoid"))

        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
            ),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,
            callbacks=callbacks,
            verbose=0,
        )

        # --------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------
        probabilities = model.predict(X_test, verbose=0).flatten()
        predictions = (probabilities >= 0.5).astype(int)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        try:
            auc = roc_auc_score(y_test, probabilities)
        except:
            auc = 0.0

        # --------------------------------------------------
        # METRICS
        # --------------------------------------------------
        st.subheader("📌 Model Performance")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{accuracy:.2%}")
        m2.metric("Precision", f"{precision:.2%}")
        m3.metric("Recall", f"{recall:.2%}")
        m4.metric("F1 Score", f"{f1:.2%}")
        m5.metric("ROC AUC", f"{auc:.2%}")

        # --------------------------------------------------
        # TRAINING LOSS
        # --------------------------------------------------
        st.subheader("📉 Training History")

        loss_fig = go.Figure()
        loss_fig.add_trace(
            go.Scatter(
                y=history.history["loss"],
                mode="lines",
                name="Training Loss",
            )
        )

        loss_fig.add_trace(
            go.Scatter(
                y=history.history["val_loss"],
                mode="lines",
                name="Validation Loss",
            )
        )

        st.plotly_chart(loss_fig, use_container_width=True)

        # --------------------------------------------------
        # SIGNAL CHART
        # --------------------------------------------------
        chart_df = pd.DataFrame(
            {
                "Date": test_dates,
                "Close": test_closes,
                "Probability": probabilities,
                "Prediction": predictions,
            }
        )

        buy_points = chart_df[chart_df["Probability"] >= 0.65]
        sell_points = chart_df[chart_df["Probability"] <= 0.20]

        st.subheader("🟢 BUY / 🔴 SELL Signals")

        signal_fig = go.Figure()

        signal_fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["Close"],
                mode="lines",
                name="Close Price",
            )
        )

        signal_fig.add_trace(
            go.Scatter(
                x=buy_points["Date"],
                y=buy_points["Close"],
                mode="markers",
                name="BUY",
                marker=dict(size=10, color="green", symbol="triangle-up"),
            )
        )

        signal_fig.add_trace(
            go.Scatter(
                x=sell_points["Date"],
                y=sell_points["Close"],
                mode="markers",
                name="SELL",
                marker=dict(size=10, color="red", symbol="triangle-down"),
            )
        )

        st.plotly_chart(signal_fig, use_container_width=True)

        # --------------------------------------------------
        # PREDICTION TABLE
        # --------------------------------------------------
        with st.expander("📄 Show Prediction Table"):
            display_df = chart_df.copy()
            display_df["Probability"] = display_df["Probability"].round(3)
            st.dataframe(display_df.tail(30))

        # --------------------------------------------------
        # TUNING GUIDE
        # --------------------------------------------------
        st.subheader("🛠 Hyperparameter Guide")

        tuning_df = pd.DataFrame(
            {
                "Parameter": [
                    "Lookback Window",
                    "Forecast Horizon",
                    "BUY Threshold",
                    "LSTM Units",
                    "Dropout Rate",
                ],
                "Purpose": [
                    "How many past days the model sees",
                    "How far ahead the model predicts",
                    "Higher threshold makes BUY signals stricter",
                    "More units increase complexity and overfitting risk",
                    "Higher dropout reduces overfitting but can weaken learning",
                ],
            }
        )

        st.table(tuning_df)

        # --------------------------------------------------
        # WARNING
        # --------------------------------------------------
        st.warning(
            "⚠️ This project is for educational purposes only. Do not use these predictions for real-money investment decisions."
        )
