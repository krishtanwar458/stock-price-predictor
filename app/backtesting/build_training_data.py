import os
import sys
from typing import List

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.services.indicators import calculate_indicators


TICKERS: List[str] = [
    # US Tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AMD",

    # US Growth / Volatile
    "TSLA", "COIN", "PLTR", "SNOW", "RIVN",

    # Financials
    "JPM", "BAC", "GS", "HDB",

    # Consumer
    "WMT", "COST", "NKE", "SBUX",

    # Industrials / Airlines / Travel
    "BA", "LUV", "DAL", "AAL", "NCLH", "CCL",

    # Energy
    "XOM", "CVX", "OXY",

    # ETFs
    "SPY", "QQQ", "IWM", "XLF", "XLK",

    # India
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",

    # Volatile / small caps
    "SOFI", "AFRM", "UPST",
]

BENCHMARK_TICKERS = ["SPY", "QQQ"]
TARGET_HORIZON_DAYS = 5
VOL_THRESHOLD_MULT = 1.0
MIN_ABS_TARGET_THRESHOLD = 0.01


def fetch_history(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    df = df.reset_index()

    cols = {c.lower(): c for c in df.columns}
    if "date" in cols:
        date_col = cols["date"]
    elif "datetime" in cols:
        date_col = cols["datetime"]
    elif "index" in cols:
        date_col = cols["index"]
    else:
        raise ValueError(f"{ticker}: could not find a date column. Got columns: {list(df.columns)}")

    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])

    required_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing expected columns {missing}. Got columns: {list(df.columns)}")

    return df[["date", "open", "high", "low", "close", "adj_close", "volume"]].copy()


def build_benchmark_context(period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    benchmark_frames = []

    for benchmark in BENCHMARK_TICKERS:
        bench_df = fetch_history(benchmark, period=period, interval=interval)
        bench_df = calculate_indicators(bench_df)

        eps = 1e-9
        bench_df[f"{benchmark.lower()}_ret_3d_past"] = bench_df["close"].pct_change(3)
        bench_df[f"{benchmark.lower()}_ret_5d_past"] = bench_df["close"].pct_change(5)
        bench_df[f"{benchmark.lower()}_ret_20d_past"] = bench_df["close"].pct_change(20)
        bench_df[f"{benchmark.lower()}_volatility_20d"] = bench_df["close"].pct_change().rolling(20).std()
        bench_df[f"{benchmark.lower()}_trend_strength"] = bench_df["close"] / (bench_df["sma_200"] + eps) - 1
        bench_df[f"{benchmark.lower()}_close_to_sma50"] = bench_df["close"] / (bench_df["sma_50"] + eps) - 1
        bench_df[f"{benchmark.lower()}_sma20_to_sma50"] = bench_df["sma_20"] / (bench_df["sma_50"] + eps) - 1

        keep_cols = [
            "date",
            f"{benchmark.lower()}_ret_3d_past",
            f"{benchmark.lower()}_ret_5d_past",
            f"{benchmark.lower()}_ret_20d_past",
            f"{benchmark.lower()}_volatility_20d",
            f"{benchmark.lower()}_trend_strength",
            f"{benchmark.lower()}_close_to_sma50",
            f"{benchmark.lower()}_sma20_to_sma50",
        ]
        benchmark_frames.append(bench_df[keep_cols].copy())

    benchmark_context = benchmark_frames[0]
    for other in benchmark_frames[1:]:
        benchmark_context = benchmark_context.merge(other, on="date", how="outer")

    benchmark_context = benchmark_context.sort_values("date").reset_index(drop=True)
    return benchmark_context


def add_benchmark_context(df: pd.DataFrame, benchmark_context: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.merge(benchmark_context, on="date", how="left")
    return df

def add_cross_asset_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-9

    df["spy_vs_stock_ret_5d"] = df["ret_5d_past"] - df["spy_ret_5d_past"]
    df["spy_vs_stock_ret_20d"] = df["ret_20d_past"] - df["spy_ret_20d_past"]
    df["qqq_vs_stock_ret_5d"] = df["ret_5d_past"] - df["qqq_ret_5d_past"]
    df["qqq_vs_stock_ret_20d"] = df["ret_20d_past"] - df["qqq_ret_20d_past"]

    df["spy_vs_stock_trend"] = df["trend_strength"] - df["spy_trend_strength"]
    df["qqq_vs_stock_trend"] = df["trend_strength"] - df["qqq_trend_strength"]

    df["volatility_vs_spy"] = df["volatility_20d"] / (df["spy_volatility_20d"] + eps)
    df["volatility_vs_qqq"] = df["volatility_20d"] / (df["qqq_volatility_20d"] + eps)

    return df


def add_future_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["ret_3d"] = df["close"].shift(-3) / df["close"] - 1
    df["ret_5d"] = df["close"].shift(-5) / df["close"] - 1
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    eps = 1e-9

    df["close_to_sma20"] = df["close"] / (df["sma_20"] + eps) - 1
    df["close_to_sma50"] = df["close"] / (df["sma_50"] + eps) - 1
    df["close_to_sma200"] = df["close"] / (df["sma_200"] + eps) - 1
    df["sma20_to_sma50"] = df["sma_20"] / (df["sma_50"] + eps) - 1
    df["ema12_to_ema26"] = df["ema_12"] / (df["ema_26"] + eps) - 1

    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (df["bb_mid"] + eps)
    df["bb_position"] = (df["close"] - df["bb_mid"]) / ((df["bb_upper"] - df["bb_lower"]) + eps)
    df["dist_to_bb_upper"] = df["bb_upper"] / (df["close"] + eps) - 1
    df["dist_to_bb_lower"] = df["close"] / (df["bb_lower"] + eps) - 1

    df["ret_1d_past"] = df["close"].pct_change(1)
    df["ret_3d_past"] = df["close"].pct_change(3)
    df["ret_5d_past"] = df["close"].pct_change(5)
    df["ret_20d_past"] = df["close"].pct_change(20)

    df["volatility_5d"] = df["close"].pct_change().rolling(5).std()
    df["volatility_20d"] = df["close"].pct_change().rolling(20).std()

    df["trend_strength"] = df["close"] / (df["sma_200"] + eps) - 1
    df["vol_ratio_20d"] = df["volume"] / (df["volume"].rolling(20).mean() + eps)

    df["intraday_range_pct"] = (df["high"] - df["low"]) / (df["close"] + eps)
    df["close_to_20d_high"] = df["close"] / (df["close"].rolling(20).max() + eps) - 1
    df["close_to_20d_low"] = df["close"] / (df["close"].rolling(20).min() + eps) - 1

    return df


def add_rule_based_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    score = pd.Series(0, index=df.index, dtype="float64")

    score += np.where(df["close"] > df["sma_20"], 1, np.where(df["close"] < df["sma_20"], -1, 0))
    score += np.where(df["close"] > df["sma_50"], 1, np.where(df["close"] < df["sma_50"], -1, 0))
    score += np.where(df["sma_20"] > df["sma_50"], 1, np.where(df["sma_20"] < df["sma_50"], -1, 0))
    score += np.where(df["macd"] > df["macd_signal"], 1, np.where(df["macd"] < df["macd_signal"], -1, 0))
    score += np.where(df["rsi_14"] < 30, 1, np.where(df["rsi_14"] > 70, -1, 0))
    score += np.where(df["close"] < df["bb_lower"], 1, 0)
    score += np.where(df["close"] > df["bb_upper"], -1, 0)

    df["raw_rule_score"] = score
    df["normalized_rule_score"] = score / 6.0

    return df


def add_target(
    df: pd.DataFrame,
    horizon_days: int = TARGET_HORIZON_DAYS,
    vol_threshold_mult: float = VOL_THRESHOLD_MULT,
    min_abs_threshold: float = MIN_ABS_TARGET_THRESHOLD,
) -> pd.DataFrame:
    df = df.copy()

    if horizon_days != 5:
        raise ValueError("Current pipeline supports TARGET_HORIZON_DAYS = 5 only.")

    dynamic_threshold = vol_threshold_mult * df["volatility_20d"] * np.sqrt(horizon_days)
    df["target_threshold"] = np.maximum(dynamic_threshold, min_abs_threshold)

    df["target"] = np.select(
        [
            df["ret_5d"] >= df["target_threshold"],
            df["ret_5d"] <= -df["target_threshold"],
        ],
        ["BUY", "SELL"],
        default="HOLD",
    )

    df["target_code"] = df["target"].map({"SELL": -1, "HOLD": 0, "BUY": 1})
    return df


def build_dataset_for_ticker(
    ticker: str,
    benchmark_context: pd.DataFrame,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    df = fetch_history(ticker=ticker, period=period, interval=interval)
    df = calculate_indicators(df)
    df = add_future_returns(df)
    df = add_engineered_features(df)
    df = add_benchmark_context(df, benchmark_context)
    df = add_cross_asset_features(df)
    df["ticker"] = ticker
    df = add_rule_based_score(df)
    df = add_target(df)

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    feature_cols = [
        "ticker",
        "date",
        "close",
        "volume",
        "sma_20",
        "sma_50",
        "sma_200",
        "ema_12",
        "ema_26",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "bb_mid",
        "bb_upper",
        "bb_lower",
        "close_to_sma20",
        "close_to_sma50",
        "close_to_sma200",
        "sma20_to_sma50",
        "ema12_to_ema26",
        "bb_width",
        "bb_position",
        "dist_to_bb_upper",
        "dist_to_bb_lower",
        "ret_1d_past",
        "ret_3d_past",
        "ret_5d_past",
        "ret_20d_past",
        "volatility_5d",
        "volatility_20d",
        "trend_strength",
        "vol_ratio_20d",
        "intraday_range_pct",
        "close_to_20d_high",
        "close_to_20d_low",
        "spy_ret_3d_past",
        "spy_ret_5d_past",
        "spy_ret_20d_past",
        "spy_volatility_20d",
        "spy_trend_strength",
        "spy_close_to_sma50",
        "spy_sma20_to_sma50",
        "qqq_ret_3d_past",
        "qqq_ret_5d_past",
        "qqq_ret_20d_past",
        "qqq_volatility_20d",
        "qqq_trend_strength",
        "qqq_close_to_sma50",
        "qqq_sma20_to_sma50",
        "raw_rule_score",
        "normalized_rule_score",
        "ret_1d",
        "ret_3d",
        "ret_5d",
        "target_threshold",
        "target",
        "target_code",
        "spy_vs_stock_ret_5d",
        "spy_vs_stock_ret_20d",
        "qqq_vs_stock_ret_5d",
        "qqq_vs_stock_ret_20d",
        "spy_vs_stock_trend",
        "qqq_vs_stock_trend",
        "volatility_vs_spy",
        "volatility_vs_qqq",
    ]

    out = df[feature_cols].copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna()
    return out


def summarize_targets(dataset: pd.DataFrame) -> None:
    print("\n=== Target Distribution ===")
    print(dataset["target"].value_counts())
    print("\n=== Target Distribution (%) ===")
    print(dataset["target"].value_counts(normalize=True).round(4))

    print("\n=== Mean Forward Returns by Target ===")
    print(dataset.groupby("target")[["ret_1d", "ret_3d", "ret_5d"]].mean())

    print("\n=== Mean Target Threshold by Class ===")
    print(dataset.groupby("target")["target_threshold"].mean())


def main() -> None:
    all_dfs = []
    benchmark_context = build_benchmark_context()

    for ticker in TICKERS:
        try:
            ticker_df = build_dataset_for_ticker(ticker, benchmark_context=benchmark_context)
            all_dfs.append(ticker_df)
            print(f"Done: {ticker} ({len(ticker_df)} rows)")
        except Exception as exc:
            print(f"Failed: {ticker} -> {exc}")

    if not all_dfs:
        raise RuntimeError("No training data generated.")

    dataset = pd.concat(all_dfs, ignore_index=True)
    output_path = "training_data.csv"
    dataset.to_csv(output_path, index=False)

    print(f"\nSaved dataset to {output_path}")
    print(f"Dataset shape: {dataset.shape}")
    summarize_targets(dataset)


if __name__ == "__main__":
    main()