import requests
import yfinance as yf
from typing import List, Dict
from datetime import datetime, timedelta, timezone
from app.core.config import NEWS_API_KEY


TICKER_QUERY_MAP = {
    "RELIANCE.NS": [
        "Reliance Industries",
        "Reliance Industries Limited",
        "Jio",
    ],
    "AAPL": [
        "Apple",
        "Apple Inc",
    ],
}

# Get company names dynamically
def get_company_aliases_from_yahoo(ticker: str) -> List[str]:
    normalized_ticker = ticker.strip().upper()

    try:
        stock = yf.Ticker(normalized_ticker)
        info = stock.info or {}

        aliases = []
        for key in ["longName", "shortName", "displayName"]:
            value = info.get(key)
            if value and value not in aliases:
                aliases.append(value)

        return aliases
    except Exception:
        return []

# Build search query
def build_news_query(ticker: str) -> str:
    normalized_ticker = ticker.strip().upper()

    if normalized_ticker in TICKER_QUERY_MAP:
        aliases = TICKER_QUERY_MAP[normalized_ticker]
    else:
        aliases = get_company_aliases_from_yahoo(normalized_ticker)

    if aliases:
        alias_query = " OR ".join(f'"{alias}"' for alias in aliases)
        return f"({alias_query}) AND (stock OR shares OR earnings OR results OR company OR market OR revenue OR profit)"

    base = normalized_ticker.split(".")[0]
    return f'"{base}" AND (stock OR shares OR earnings OR results OR company OR market OR revenue OR profit)'


# Yahoo Finance news
def fetch_yahoo_news(ticker: str, page_size: int = 10) -> List[Dict]:
    normalized_ticker = ticker.strip().upper()

    try:
        stock = yf.Ticker(normalized_ticker)
        raw_items = stock.news or []
    except Exception:
        raw_items = []

    cleaned_articles = []

    for item in raw_items[:page_size]:
        content = item.get("content", {}) if isinstance(item, dict) else {}
        title = content.get("title") or item.get("title")
        summary = content.get("summary") or item.get("summary")
        source = content.get("provider", {}).get("displayName") or item.get("publisher")
        url = content.get("canonicalUrl", {}).get("url") or item.get("link") or item.get("url")

        pub_ts = content.get("pubDate") or item.get("providerPublishTime")
        published_at = None
        if isinstance(pub_ts, str):
            published_at = pub_ts
        elif isinstance(pub_ts, (int, float)):
            published_at = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()

        cleaned_articles.append(
            {
                "title": title,
                "description": summary,
                "source": source or "Yahoo Finance",
                "published_at": published_at,
                "url": url,
                "source_type": "yahoo_finance",
            }
        )

    return cleaned_articles


# NewsAPI backup news
def fetch_newsapi_news(ticker: str, days_back: int = 7, page_size: int = 10) -> List[Dict]:
    if not NEWS_API_KEY:
        return []

    query = build_news_query(ticker)
    date_from = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    url = "https://newsapi.org/v2/everything"

    params = {
        "q": query,
        "from": date_from,
        "sortBy": "publishedAt",
        "language": "en",
        "pageSize": page_size,
        "apiKey": NEWS_API_KEY,
    }

    response = requests.get(url, params=params, timeout=15)

    if response.status_code != 200:
        raise Exception(f"News API error: {response.text}")

    data = response.json()
    articles = data.get("articles", [])

    cleaned_articles = []
    for article in articles:
        cleaned_articles.append(
            {
                "title": article.get("title"),
                "description": article.get("description"),
                "source": article.get("source", {}).get("name"),
                "published_at": article.get("publishedAt"),
                "url": article.get("url"),
                "source_type": "newsapi",
            }
        )

    return cleaned_articles


# Deduplicate combined articles
def deduplicate_articles(articles: List[Dict]) -> List[Dict]:
    seen = set()
    deduped = []

    for article in articles:
        title = (article.get("title") or "").strip().lower()
        url = (article.get("url") or "").strip().lower()
        key = url or title

        if not key or key in seen:
            continue

        seen.add(key)
        deduped.append(article)

    return deduped


# Main news fetch function
def fetch_news(ticker: str, days_back: int = 7, page_size: int = 10) -> List[Dict]:
    yahoo_articles = fetch_yahoo_news(ticker=ticker, page_size=page_size)
    newsapi_articles = fetch_newsapi_news(ticker=ticker, days_back=days_back, page_size=page_size)

    combined_articles = yahoo_articles + newsapi_articles
    combined_articles = deduplicate_articles(combined_articles)

    return combined_articles[: max(page_size, 10)]