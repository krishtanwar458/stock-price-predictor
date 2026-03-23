from typing import Dict, Any

NEUTRAL_THRESHOLD = 0.1000001


def _map_final_signal(score: float) -> str:
    if score >= 0.35:
        return "BUY"
    elif score <= -0.35:
        return "SELL"
    return "HOLD"


def _agreement_label(technical_score: float, news_score: float) -> str:
    tech_neutral = abs(technical_score) < NEUTRAL_THRESHOLD
    news_neutral = abs(news_score) < NEUTRAL_THRESHOLD

    if tech_neutral or news_neutral:
        return "partial"

    same_direction = (technical_score > 0 and news_score > 0) or (
        technical_score < 0 and news_score < 0
    )

    if same_direction:
        return "aligned"
    return "conflict"


def analyze_combined_signal(
    technical_result: Dict[str, Any],
    news_sentiment: Dict[str, Any],
    technical_weight: float = 0.7,
    news_weight: float = 0.3,
) -> Dict[str, Any]:
    technical_score = float(technical_result.get("normalized_score", 0.0))

    # Support both nested and flat news sentiment shapes
    sentiment_payload = news_sentiment.get("news_sentiment", news_sentiment)
    news_score = float(sentiment_payload.get("news_score", 0.0))

    final_score = round(
        technical_weight * technical_score + news_weight * news_score,
        3,
    )

    final_signal = _map_final_signal(final_score)
    agreement = _agreement_label(technical_score, news_score)

    if agreement == "aligned":
        final_confidence = min(
            1.0,
            round(
                0.65 * float(technical_result.get("confidence", 0.0))
                + 0.35 * float(sentiment_payload.get("confidence", 0.0)),
                3,
            ),
        )
    elif agreement == "conflict":
        final_confidence = max(
            0.0,
            round(
                0.5 * (
                    0.65 * float(technical_result.get("confidence", 0.0))
                    + 0.35 * float(sentiment_payload.get("confidence", 0.0))
                ),
                3,
            ),
        )
    else:
        final_confidence = round(
            0.65 * float(technical_result.get("confidence", 0.0))
            + 0.35 * float(sentiment_payload.get("confidence", 0.0)),
            3,
        )

    reasoning_parts = []

    technical_signal = technical_result.get("signal", "HOLD")
    news_direction = sentiment_payload.get("news_direction", "neutral")

    reasoning_parts.append(
        f"Technicals are {technical_signal.lower()} with normalized score {technical_score}."
    )
    reasoning_parts.append(
        f"News sentiment is {news_direction} with score {news_score}."
    )

    if agreement == "aligned":
        reasoning_parts.append("Technical and news signals are aligned.")
    elif agreement == "conflict":
        reasoning_parts.append("Technical and news signals are in conflict.")
    else:
        reasoning_parts.append("Only one side is directional, so agreement is partial.")

    return {
        "technical_signal": technical_result.get("signal"),
        "technical_score": technical_result.get("score"),
        "technical_normalized_score": technical_score,
        "news_direction": news_direction,
        "news_score": news_score,
        "final_score": final_score,
        "final_signal": final_signal,
        "agreement": agreement,
        "final_confidence": round(final_confidence, 3),
        "reasoning": " ".join(reasoning_parts),
    }