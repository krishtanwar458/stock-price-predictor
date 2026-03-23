from fastapi import APIRouter, HTTPException, Query
import pandas as pd
import numpy as np

from app.services.market_data import get_price_history
from app.services.indicators import calculate_indicators
from app.services.signals import generate_signal
from app.services.news import fetch_news
from app.services.llm_news_filter import filter_news_with_llm
from app.services.news_sentiment import get_news_sentiment
from app.services.final_analysis import analyze_combined_signal

router = APIRouter()


@router.get("/")
def root():
    return {"message": "Stock Price Predictor API is running"}


@router.get("/health")
def health_check():
    return {"status": "ok"}


@router.get("/price-history")
def price_history(
    ticker: str = Query(..., min_length=1, description="Ticker, e.g. AAPL or 000001"),
    period: str = Query("1y", description="Examples: 1mo, 3mo, 6mo, 1y, 2y, 5y, max"),
    interval: str = Query("1d", description="Examples: 1d, 1wk, 1mo"),
    provider: str = Query("auto", description="auto, yahoo, akshare"),
):
    try:
        return get_price_history(
            ticker=ticker,
            period=period,
            interval=interval,
            provider=provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected server error: {str(exc)}")


@router.get("/indicators")
def indicators(
    ticker: str = Query(...),
    period: str = Query("1y"),
    interval: str = Query("1d"),
    provider: str = Query("auto"),
):
    try:
        raw_data = get_price_history(
            ticker=ticker,
            period=period,
            interval=interval,
            provider=provider,
        )

        df = pd.DataFrame(raw_data["data"])
        df = calculate_indicators(df)

        # Convert invalid JSON float values to real Python None
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.astype(object)
        df = df.where(pd.notna(df), None)

        series = df.to_dict(orient="records")
        latest_row = series[-1] if series else {}

        return {
            "ticker": ticker,
            "provider": raw_data["provider"],
            "series": series,
            "latest": latest_row,
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indicators endpoint failed: {str(exc)}")

@router.get("/signal")
def signal(
    ticker: str = Query(...),
    period: str = Query("1y"),
    interval: str = Query("1d"),
    provider: str = Query("auto"),
):
    try:
        raw_data = get_price_history(
            ticker=ticker,
            period=period,
            interval=interval,
            provider=provider,
        )

        df = pd.DataFrame(raw_data["data"])
        df = calculate_indicators(df)

        # Convert invalid JSON float values to real Python None
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.astype(object)
        df = df.where(pd.notna(df), None)

        series = df.to_dict(orient="records")
        latest_row = series[-1] if series else {}

        signal_output = generate_signal(latest_row)

        return {
            "ticker": ticker,
            "provider": raw_data["provider"],
            "latest": latest_row,
            "signal_analysis": signal_output,
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Signal endpoint failed: {str(exc)}")
    
@router.get("/news")
def news(ticker: str = Query(...)):
    try:
        articles = fetch_news(ticker)
        return {
            "ticker": ticker,
            "articles": articles,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"News endpoint failed: {str(exc)}")
    
@router.get("/news-filtered")
def news_filtered(ticker: str):
    try:
        articles = fetch_news(ticker)
        result = filter_news_with_llm(ticker, articles)
        return {
            "ticker": ticker,
            "filtered_articles": result["filtered_articles"],
            "summary": result["summary"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@router.get("/news-sentiment")
def news_sentiment(ticker: str = Query(...)):
    try:
        articles = fetch_news(ticker)
        filtered_result = filter_news_with_llm(ticker, articles)

        sentiment_result = get_news_sentiment(
            ticker=ticker,
            filtered_articles=filtered_result["filtered_articles"],
            summary=filtered_result["summary"],
        )

        return {
            "ticker": ticker,
            "filtered_articles": filtered_result["filtered_articles"],
            "news_summary": filtered_result["summary"],
            "news_sentiment": sentiment_result,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"News sentiment endpoint failed: {str(exc)}")

@router.get("/analyze")
def analyze(
    ticker: str = Query(...),
    period: str = Query("1y"),
    interval: str = Query("1d"),
    provider: str = Query("auto"),
):
    try:
        raw_data = get_price_history(
            ticker=ticker,
            period=period,
            interval=interval,
            provider=provider,
        )

        df = pd.DataFrame(raw_data["data"])
        df = calculate_indicators(df)

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.astype(object)
        df = df.where(pd.notna(df), None)

        series = df.to_dict(orient="records")
        latest_row = series[-1] if series else {}

        technical_result = generate_signal(latest_row)

        raw_articles = fetch_news(ticker)
        filtered_result = filter_news_with_llm(ticker, raw_articles)

        news_sentiment = get_news_sentiment(
            ticker=ticker,
            filtered_articles=filtered_result["filtered_articles"],
            summary=filtered_result["summary"],
        )

        final_analysis = analyze_combined_signal(
            technical_result=technical_result,
            news_sentiment=news_sentiment,
        )

        return {
            "ticker": ticker,
            "provider": raw_data["provider"],
            "latest": latest_row,
            "technical_analysis": technical_result,
            "filtered_articles": filtered_result["filtered_articles"],
            "news_summary": filtered_result["summary"],
            "news_sentiment": news_sentiment,
            "final_analysis": final_analysis,
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analyze endpoint failed: {str(exc)}")