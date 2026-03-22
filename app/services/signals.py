from typing import Any, Dict, List


def _is_valid(value: Any) -> bool:
    return value is not None


def generate_signal(latest_row: Dict[str, Any]) -> Dict[str, Any]:
    score = 0
    reasons: List[str] = []

    close = latest_row.get("close")
    sma_20 = latest_row.get("sma_20")
    sma_50 = latest_row.get("sma_50")
    rsi_14 = latest_row.get("rsi_14")
    macd = latest_row.get("macd")
    macd_signal = latest_row.get("macd_signal")
    bb_upper = latest_row.get("bb_upper")
    bb_lower = latest_row.get("bb_lower")

    # -------------------------
    # Trend
    # -------------------------
    if _is_valid(close) and _is_valid(sma_20):
        if close > sma_20:
            score += 1
            reasons.append("Close is above SMA 20, which supports a bullish short-term trend.")
        elif close < sma_20:
            score -= 1
            reasons.append("Close is below SMA 20, which suggests short-term weakness.")

    if _is_valid(close) and _is_valid(sma_50):
        if close > sma_50:
            score += 1
            reasons.append("Close is above SMA 50, which supports a bullish medium-term trend.")
        elif close < sma_50:
            score -= 1
            reasons.append("Close is below SMA 50, which suggests medium-term weakness.")

    if _is_valid(sma_20) and _is_valid(sma_50):
        if sma_20 > sma_50:
            score += 1
            reasons.append("SMA 20 is above SMA 50, indicating bullish trend structure.")
        elif sma_20 < sma_50:
            score -= 1
            reasons.append("SMA 20 is below SMA 50, indicating bearish trend structure.")

    # -------------------------
    # Momentum
    # -------------------------
    if _is_valid(macd) and _is_valid(macd_signal):
        if macd > macd_signal:
            score += 1
            reasons.append("MACD is above the signal line, showing improving bullish momentum.")
        elif macd < macd_signal:
            score -= 1
            reasons.append("MACD is below the signal line, showing weakening momentum or bearish pressure.")

    # -------------------------
    # RSI
    # -------------------------
    if _is_valid(rsi_14):
        if rsi_14 < 30:
            score += 1
            reasons.append("RSI is below 30, which suggests oversold conditions and rebound potential.")
        elif rsi_14 > 70:
            score -= 1
            reasons.append("RSI is above 70, which suggests overbought conditions and upside caution.")

    # -------------------------
    # Bollinger context
    # -------------------------
    if _is_valid(close) and _is_valid(bb_lower):
        if close < bb_lower:
            score += 1
            reasons.append("Close is below the lower Bollinger Band, which may indicate oversold conditions.")

    if _is_valid(close) and _is_valid(bb_upper):
        if close > bb_upper:
            score -= 1
            reasons.append("Close is above the upper Bollinger Band, which may indicate overextension.")

    # -------------------------
    # Final signal mapping
    # -------------------------
    if score >= 3:
        signal = "BUY"
    elif score <= -3:
        signal = "SELL"
    else:
        signal = "HOLD"

    # Max absolute score in current v1 logic = 6
    confidence = round(abs(score) / 6, 2)

    # -------------------------
    # Risk assessment
    # -------------------------
    risk = "LOW"

    if (_is_valid(rsi_14) and (rsi_14 > 75 or rsi_14 < 25)) or \
       (_is_valid(close) and _is_valid(bb_upper) and close > bb_upper) or \
       (_is_valid(close) and _is_valid(bb_lower) and close < bb_lower):
        risk = "HIGH"
    else:
        trend_bullish = (
            _is_valid(close) and _is_valid(sma_20) and _is_valid(sma_50) and _is_valid(sma_20) and
            close > sma_20 and close > sma_50 and sma_20 > sma_50
        )
        trend_bearish = (
            _is_valid(close) and _is_valid(sma_20) and _is_valid(sma_50) and _is_valid(sma_20) and
            close < sma_20 and close < sma_50 and sma_20 < sma_50
        )
        macd_bullish = _is_valid(macd) and _is_valid(macd_signal) and macd > macd_signal
        macd_bearish = _is_valid(macd) and _is_valid(macd_signal) and macd < macd_signal

        if (trend_bullish and macd_bearish) or (trend_bearish and macd_bullish):
            risk = "MEDIUM"

    return {
        "signal": signal,
        "score": score,
        "confidence": confidence,
        "risk": risk,
        "reasons": reasons,
    }