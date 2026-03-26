import pandas as pd
import numpy as np
import yfinance as yf
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.services.indicators import calculate_indicators
from app.services.signals import generate_signal


TICKERS = ["AAPL", "TSLA", "NVDA", "NCLH", "LUV", "RELIANCE.NS", "IDEA.NS", "HDB"]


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

    # Flatten MultiIndex columns from yfinance if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    # Normalize column names
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    # Move index into a real column
    df = df.reset_index()

    # Normalize the date column name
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
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    required_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing expected columns {missing}. Got columns: {list(df.columns)}")

    return df[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def add_future_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["ret_3d"] = df["close"].shift(-3) / df["close"] - 1
    df["ret_5d"] = df["close"].shift(-5) / df["close"] - 1
    return df


def run_backtest_for_ticker(ticker: str) -> pd.DataFrame:
    df = fetch_history(ticker)
    df = calculate_indicators(df)
    df = add_future_returns(df)

    rows = []
    for _, row in df.iterrows():
        latest_row = row.to_dict()
        signal_result = generate_signal(latest_row)

        signal = signal_result["signal"]
        if signal == "BUY":
            position = 1
        elif signal == "SELL":
            position = -1
        else:
            position = 0

        rows.append({
            "ticker": ticker,
            "date": latest_row.get("date"),
            "close": latest_row.get("close"),
            "signal": signal,
            "position": position,
            "score": signal_result["score"],
            "normalized_score": signal_result["normalized_score"],
            "confidence": signal_result["confidence"],
            "risk": signal_result["risk"],
            "ret_1d": latest_row.get("ret_1d"),
            "ret_3d": latest_row.get("ret_3d"),
            "ret_5d": latest_row.get("ret_5d"),
        })

    out = pd.DataFrame(rows)
    out = out.dropna(subset=["ret_1d", "ret_3d", "ret_5d"])
    out["strategy_ret_1d"] = out["position"] * out["ret_1d"]
    out["strategy_ret_3d"] = out["position"] * out["ret_3d"]
    out["strategy_ret_5d"] = out["position"] * out["ret_5d"]
    return out


def summarize_results(results: pd.DataFrame) -> None:
    print("\n=== By Signal ===")
    signal_summary = results.groupby("signal")[["ret_1d", "ret_3d", "ret_5d"]].agg(["count", "mean", "median"])
    print(signal_summary)

    print("\n=== Positive Return Rate by Signal ===")
    for horizon in ["ret_1d", "ret_3d", "ret_5d"]:
        temp = results.groupby("signal")[horizon].apply(lambda x: (x > 0).mean())
        print(f"\n{horizon}")
        print(temp)

    print("\n=== By Raw Score ===")
    score_summary = results.groupby("score")[["ret_1d", "ret_3d", "ret_5d"]].mean()
    print(score_summary.sort_index())

    print("\n=== Strategy Return Means ===")
    print(results[["strategy_ret_1d", "strategy_ret_3d", "strategy_ret_5d"]].mean())

    print("\n=== Strategy Return by Signal ===")
    print(results.groupby("signal")[["strategy_ret_1d", "strategy_ret_3d", "strategy_ret_5d"]].mean())


def main():
    all_results = []

    for ticker in TICKERS:
        try:
            ticker_df = run_backtest_for_ticker(ticker)
            all_results.append(ticker_df)
            print(f"Done: {ticker}")
        except Exception as e:
            print(f"Failed: {ticker} -> {e}")

    if not all_results:
        raise RuntimeError("No backtest results generated.")

    results = pd.concat(all_results, ignore_index=True)
    results.to_csv("backtest_results.csv", index=False)

    summarize_results(results)
    print("\nSaved results to backtest_results.csv")


if __name__ == "__main__":
    main()