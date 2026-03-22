import pandas as pd
import numpy as np


# Moving Averages

def compute_sma(df: pd.DataFrame, window: int) -> pd.Series:
    return df["close"].rolling(window=window).mean()


def compute_ema(df: pd.DataFrame, window: int) -> pd.Series:
    return df["close"].ewm(span=window, adjust=False).mean()


# RSI

def compute_rsi(df: pd.DataFrame, window: int = 14) -> pd.Series:
    delta = df["close"].diff()

    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    gain = pd.Series(gain, index=df.index)
    loss = pd.Series(loss, index=df.index)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


# MACD

def compute_macd(df: pd.DataFrame):
    ema_12 = compute_ema(df, 12)
    ema_26 = compute_ema(df, 26)

    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal

    return macd, signal, histogram


# Bollinger Bands

def compute_bollinger_bands(df: pd.DataFrame, window: int = 20):
    sma = compute_sma(df, window)
    std = df["close"].rolling(window=window).std()

    upper = sma + (2 * std)
    lower = sma - (2 * std)

    return sma, upper, lower


# Main function

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Moving averages
    df["sma_20"] = compute_sma(df, 20)
    df["sma_50"] = compute_sma(df, 50)
    df["sma_200"] = compute_sma(df, 200)

    df["ema_12"] = compute_ema(df, 12)
    df["ema_26"] = compute_ema(df, 26)

    # RSI
    df["rsi_14"] = compute_rsi(df, 14)

    # MACD
    macd, signal, hist = compute_macd(df)
    df["macd"] = macd
    df["macd_signal"] = signal
    df["macd_hist"] = hist

    # Bollinger Bands
    bb_mid, bb_upper, bb_lower = compute_bollinger_bands(df)
    df["bb_mid"] = bb_mid
    df["bb_upper"] = bb_upper
    df["bb_lower"] = bb_lower

    return df