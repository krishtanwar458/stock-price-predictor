# app/backtesting/build_news_features.py

import os
import sys
import time
import hashlib

import pandas as pd
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.core.config import FINNHUB_API_KEY
from app.services.news_sentiment import get_news_sentiment


def _parse_published_at(value):
    if value is None:
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


def fetch_finnhub_news_for_range(ticker: str, start_date, end_date):
    if not FINNHUB_API_KEY:
        raise ValueError("FINNHUB_API_KEY is not set")

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")

    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")

    url = "https://finnhub.io/api/v1/company-news"
    params = {
        "symbol": ticker,
        "from": start_ts.strftime("%Y-%m-%d"),
        "to": end_ts.strftime("%Y-%m-%d"),
        "token": FINNHUB_API_KEY,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    articles = response.json() or []

    cleaned_articles = []
    for article in articles:
        cleaned_articles.append(
            {
                "title": article.get("headline"),
                "description": article.get("summary"),
                "source": article.get("source") or "Finnhub",
                "published_at": article.get("datetime"),
                "url": article.get("url"),
                "source_type": "finnhub",
            }
        )

    return cleaned_articles


def _article_set_signature(articles) -> str:
    parts = []
    for article in articles:
        title = (article.get("title") or "").strip().lower()
        url = (article.get("url") or "").strip().lower()
        published_at = (article.get("published_at") or "").strip().lower()
        parts.append(f"{title}|{url}|{published_at}")

    joined = "||".join(sorted(parts))
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


TICKERS = [
    "AAPL",
    "TSLA",
    "NVDA",
]

SLEEP_SECONDS = 0.1


def build_news_features_for_ticker(ticker: str, dates):
    rows = []
    sentiment_cache = {}

    if not dates:
        return pd.DataFrame(rows)

    min_date = pd.Timestamp(min(dates)) - pd.Timedelta(days=5)
    max_date = pd.Timestamp(max(dates))

    try:
        raw_articles = fetch_finnhub_news_for_range(
            ticker=ticker,
            start_date=min_date,
            end_date=max_date,
        )
    except Exception as e:
        print(f"{ticker} | initial Finnhub fetch failed: {e}")
        raw_articles = []

    normalized_articles = []
    for article in raw_articles:
        published_at = _parse_published_at(article.get("published_at"))
        if published_at is None:
            continue
        article_copy = dict(article)
        article_copy["published_at"] = published_at
        normalized_articles.append(article_copy)

    for date in dates:
        try:
            end_ts = pd.Timestamp(date)
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            else:
                end_ts = end_ts.tz_convert("UTC")

            start_ts = end_ts - pd.Timedelta(days=5)

            filtered_articles = []
            for article in normalized_articles:
                if start_ts <= article["published_at"] <= end_ts:
                    article_copy = dict(article)
                    article_copy["published_at"] = article_copy["published_at"].isoformat()
                    filtered_articles.append(article_copy)

            signature = _article_set_signature(filtered_articles)

            if signature in sentiment_cache:
                sentiment = sentiment_cache[signature]
            else:
                sentiment_output = get_news_sentiment(
                    ticker=ticker,
                    filtered_articles=filtered_articles,
                )
                sentiment = sentiment_output.get("news_sentiment", {})
                sentiment_cache[signature] = sentiment

            rows.append({
                "ticker": ticker,
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "news_sentiment_score": float(sentiment.get("news_score", 0.0) or 0.0),
                "news_article_count": float(len(filtered_articles)),
                "news_confidence": float(sentiment.get("confidence", 0.0) or 0.0),
            })

            print(
                f"{ticker} | {pd.Timestamp(date).strftime('%Y-%m-%d')} | "
                f"range_articles={len(normalized_articles)} | filtered_articles={len(filtered_articles)} | "
                f"cached={'yes' if signature in sentiment_cache else 'no'} | DONE"
            )
            time.sleep(SLEEP_SECONDS)

        except Exception as e:
            print(f"{ticker} | {pd.Timestamp(date).strftime('%Y-%m-%d')} FAILED: {e}")
            rows.append({
                "ticker": ticker,
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "news_sentiment_score": 0.0,
                "news_article_count": 0.0,
                "news_confidence": 0.0,
            })
            time.sleep(SLEEP_SECONDS)

    return pd.DataFrame(rows)


def main():
    df = pd.read_csv("training_data.csv")
    df["date"] = pd.to_datetime(df["date"])

    all_rows = []

    tickers = sorted(df["ticker"].dropna().unique().tolist()) if TICKERS is None else TICKERS

    for ticker in tickers:
        ticker_dates = df[df["ticker"] == ticker]["date"].unique()

        ticker_df = build_news_features_for_ticker(ticker, sorted(ticker_dates))
        all_rows.append(ticker_df)

    final_df = pd.concat(all_rows, ignore_index=True)
    final_df = final_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    final_df.to_csv("news_features.csv", index=False)
    print(f"\nSaved news_features.csv with shape {final_df.shape}")


if __name__ == "__main__":
    main()