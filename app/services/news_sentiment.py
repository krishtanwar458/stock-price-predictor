from typing import List, Dict
from openai import OpenAI
from app.core.config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)


def get_news_sentiment(
    ticker: str,
    filtered_articles: List[Dict],
    summary: str = "",
) -> Dict:
    """
    Generates structured news sentiment using LLM.
    """

    if not filtered_articles:
        return {
            "news_summary": "No recent relevant news available.",
            "news_sentiment": {
                "news_direction": "neutral",
                "news_score": 0.0,
                "confidence": 0.0,
                "reasoning": "No recent relevant news available.",
            },
        }

    filtered_articles = filtered_articles[:5]

    article_inputs = []
    for i, a in enumerate(filtered_articles):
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
You are a financial news sentiment analyst.

Company ticker: {ticker}

Your task:
Analyze the following articles and determine overall sentiment for the company's STOCK OUTLOOK.

Consider:
- earnings, revenue, growth
- demand trends
- regulation
- macro impact
- competition
- major product/business developments
- investor sentiment

Only use:
- title
- description
- published_at

-----------------------------------
SCORING RULES:

news_score must be exactly one of:
-1.0, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0

Interpretation:
- 1.0 = very strong bullish impact
- 0.75 = strong bullish
- 0.5 = moderate bullish
- 0.25 = mild bullish
- 0.1 = very mild bullish
- 0.0 = neutral or mixed
- -0.1 = very mild bearish
- -0.25 = mild bearish
- -0.5 = moderate bearish
- -0.75 = strong bearish
- -1.0 = very strong bearish

confidence must be exactly one of:
0.25, 0.5, 0.75, 1.0

Interpretation:
- 0.25 = low confidence (few articles or unclear impact)
- 0.5 = moderate confidence
- 0.75 = high confidence (consistent signals)
- 1.0 = very high confidence (strong, clear, recent signal)
-----------------------------------

Rules:
- Prefer recent articles
- Ignore irrelevant mentions
- Focus ONLY on stock impact

Return ONLY valid JSON:

{{
  "news_summary": "2-3 line factual summary",
  "news_sentiment": {{
    "news_direction": "bullish | bearish | neutral",
    "news_score": 0.0,
    "confidence": 0.5,
    "reasoning": "brief explanation"
  }}
}}

Filtered news summary:
{summary}

Articles:
{article_inputs}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    content = response.choices[0].message.content

    import json

    try:
        parsed = json.loads(content)
    except Exception:
        return {
            "news_summary": "LLM parsing failed",
            "news_sentiment": {
                "news_direction": "neutral",
                "news_score": 0.0,
                "confidence": 0.0,
                "reasoning": "Parsing error",
            },
        }

    return parsed