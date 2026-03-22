from typing import List, Dict
from datetime import datetime, timezone
import json

from openai import OpenAI
from app.core.config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)


def article_age_days(published_at: str) -> float | None:
    if not published_at:
        return None
    try:
        published_dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        now_utc = datetime.now(timezone.utc)
        return (now_utc - published_dt).total_seconds() / 86400
    except Exception:
        return None



def filter_news_with_llm(ticker: str, articles: List[Dict]) -> Dict:
    """
    Filters and ranks news articles using an LLM based on:
    - company relevance
    - stock/business impact
    - recency
    """

    if not articles:
        return {
            "filtered_articles": [],
            "summary": "No articles available",
        }

    # Limit to top 10 to control cost
    articles = articles[:10]

    # Build compact input for LLM
    article_inputs = []
    for i, a in enumerate(articles):
        article_inputs.append(
            {
                "id": i,
                "title": a.get("title"),
                "description": a.get("description"),
                "source": a.get("source"),
                "published_at": a.get("published_at"),
            }
        )

    prompt = f"""
You are a financial news relevance filter.

Company ticker: {ticker}

You must evaluate each article only for relevance to the company's CURRENT STOCK OUTLOOK.

STRICT RULES:

1. Prefer company-specific articles over generic market articles.
2. Prefer newer articles over older ones.

RECENCY RULES:
- Articles within last 1-3 days → highest priority
- Articles within last 7 days → strongly preferred
- Articles within last 8-21 days → acceptable ONLY if materially important (earnings, regulation, debt, major events)
- Articles marked "low" should still usually be within the last 14 days unless there is an unusually important ongoing event.
- Articles older than 30 days → usually "low" or "irrelevant"

3. Ignore articles that only mention the company in passing.
4. Ignore generic market roundups unless the company is meaningfully discussed.
5. Focus ONLY on stock-relevant topics:
   earnings, revenue, margins, guidance, demand, supply chain,
   regulation, management changes, valuation, financing, debt,
   competition, or major business/product developments.

6. DO NOT invent facts.
   Only use:
   - title
   - description
   - source
   - published_at

CLASSIFICATION:
Each article must be exactly one of:
- "high"
- "medium"
- "low"
- "irrelevant"

OUTPUT RULES:
- Return ONLY valid JSON
- No markdown
- No extra text
- Keep MAX 5 articles as "high" or "medium"
- If fewer than 3 articles are "high" or "medium", you may include up to 2 "low" articles, but only if they are still RECENT and meaningfully relevant.
- Return empty list ONLY if nothing is meaningful

FORMAT:
{{
  "articles": [
    {{"id": 0, "relevance": "high"}},
    {{"id": 1, "relevance": "irrelevant"}}
  ],
  "summary": "2-3 sentence factual summary of recent stock-relevant news. If nothing relevant exists, say: No recent relevant news available."
}}

Articles:
{article_inputs}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    content = response.choices[0].message.content

    try:
        parsed = json.loads(content)
    except Exception:
        return {
            "filtered_articles": [],
            "summary": "LLM parsing failed",
        }

    relevance_map = {item["id"]: item["relevance"] for item in parsed.get("articles", [])}

    filtered = []
    low_candidates = []

    for i, article in enumerate(articles):
        rel = relevance_map.get(i, "irrelevant")
        age_days = article_age_days(article.get("published_at"))

        # Hard recency enforcement after the LLM responds
        if rel == "high":
            if age_days is None or age_days > 14:
                rel = "low"

        elif rel == "medium":
            if age_days is None or age_days > 21:
                rel = "low"

        elif rel == "low":
            if age_days is None or age_days > 30:
                rel = "irrelevant"

        if rel in ["high", "medium"]:
            article["llm_relevance"] = rel
            filtered.append(article)
        elif rel == "low":
            article["llm_relevance"] = rel
            low_candidates.append(article)

    # If strong coverage is thin, allow a small number of recent low-relevance articles
    recent_low_candidates = []
    for article in low_candidates:
        age_days = article_age_days(article.get("published_at"))
        if age_days is not None and age_days <= 14:
            recent_low_candidates.append(article)

    if len(filtered) < 3 and recent_low_candidates:
        slots_remaining = min(2, 5 - len(filtered), 3 - len(filtered))
        if slots_remaining > 0:
            filtered.extend(recent_low_candidates[:slots_remaining])

    if not filtered:
        return {
            "filtered_articles": [],
            "summary": "No recent relevant news available.",
        }

    return {
        "filtered_articles": filtered,
        "summary": parsed.get("summary", ""),
    }