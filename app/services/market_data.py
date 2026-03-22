from __future__ import annotations

import math
from typing import Optional

import pandas as pd
import yfinance as yf

try:
    import akshare as ak
except ImportError:
    ak = None


VALID_PERIODS = {
    "1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"
}

VALID_INTERVALS = {
    "1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"
}


def _clean_numeric(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        value = float(value)
        if math.isfinite(value):
            return value
        return None
    except (TypeError, ValueError):
        return None


def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "open", "high", "low", "close", "adj_close", "volume"]

    for col in required:
        if col not in df.columns:
            if col == "adj_close" and "close" in df.columns:
                df[col] = df["close"]
            else:
                df[col] = None

    df = df[required].copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in numeric_cols:
        df[col] = df[col].apply(_clean_numeric)

    df = df.dropna(subset=["date", "close"]).reset_index(drop=True)
    return df


def _normalize_yahoo(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Yahoo Finance returned no rows.")

    df = df.reset_index()

    flattened_cols = []
    for col in df.columns:
        if isinstance(col, tuple):
            flattened_cols.append(str(col[0]))
        else:
            flattened_cols.append(str(col))
    df.columns = flattened_cols

    rename_map = {
        "Date": "date",
        "Datetime": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)

    return _ensure_required_columns(df)


def _normalize_akshare(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("AKShare returned no rows.")

    rename_map = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "turnover",
        "振幅": "amplitude",
        "涨跌幅": "pct_change",
        "涨跌额": "price_change",
        "换手率": "turnover_rate",
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "adj_close": "adj_close",
    }

    df = df.rename(columns=rename_map)

    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]

    return _ensure_required_columns(df)


def _fetch_from_yahoo(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    return _normalize_yahoo(df)


def _fetch_from_akshare(ticker: str, period: str, interval: str) -> pd.DataFrame:
    if ak is None:
        raise ValueError("AKShare is not installed.")

    # v1 fallback:
    # this supports Chinese A-share historical daily data best.
    # Example symbols: 000001, 600519, 300750
    if interval not in {"1d"}:
        raise ValueError("AKShare fallback currently supports interval='1d' only.")

    if not ticker.isdigit():
        raise ValueError(
            "AKShare fallback v1 currently expects a numeric mainland-China symbol like '000001' or '600519'."
        )

    period_map = {
        "1mo": "daily",
        "3mo": "daily",
        "6mo": "daily",
        "1y": "daily",
        "2y": "daily",
        "5y": "daily",
        "10y": "daily",
        "max": "daily",
        "ytd": "daily",
    }

    if period not in period_map:
        raise ValueError(
            "AKShare fallback v1 currently supports period in {'1mo','3mo','6mo','1y','2y','5y','10y','ytd','max'}."
        )

    df = ak.stock_zh_a_hist(
        symbol=ticker,
        period="daily",
        adjust=""
    )

    if df.empty:
        raise ValueError("AKShare returned no rows for this symbol.")

    return _normalize_akshare(df)


def get_price_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    provider: str = "auto",
) -> dict:
    ticker = ticker.strip().upper()
    provider = provider.strip().lower()

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    if period not in VALID_PERIODS:
        raise ValueError(f"Invalid period '{period}'. Supported: {sorted(VALID_PERIODS)}")

    if interval not in VALID_INTERVALS:
        raise ValueError(f"Invalid interval '{interval}'. Supported: {sorted(VALID_INTERVALS)}")

    last_error: Optional[str] = None

    if provider in {"auto", "yahoo"}:
        try:
            df = _fetch_from_yahoo(ticker=ticker, period=period, interval=interval)
            records = df.to_dict(orient="records")
            return {
                "ticker": ticker,
                "provider": "yahoo",
                "period": period,
                "interval": interval,
                "rows": len(records),
                "data": records,
            }
        except Exception as exc:
            last_error = f"Yahoo Finance failed: {str(exc)}"
            if provider == "yahoo":
                raise ValueError(last_error)

    if provider in {"auto", "akshare"}:
        try:
            df = _fetch_from_akshare(ticker=ticker, period=period, interval=interval)
            records = df.to_dict(orient="records")
            return {
                "ticker": ticker,
                "provider": "akshare",
                "period": period,
                "interval": interval,
                "rows": len(records),
                "data": records,
            }
        except Exception as exc:
            ak_error = f"AKShare failed: {str(exc)}"
            if provider == "akshare":
                raise ValueError(ak_error)
            if last_error:
                raise ValueError(f"{last_error} | {ak_error}")
            raise ValueError(ak_error)

    raise ValueError("Provider must be one of: auto, yahoo, akshare")