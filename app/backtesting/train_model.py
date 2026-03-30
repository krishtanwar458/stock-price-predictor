import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def run_top_k_agent(
    test_df: pd.DataFrame,
    prediction_col: str,
    return_col: str,
    top_k: int = 1,
    mode: str = "short_only",
    use_regime_filter: bool = True,
    use_vol_filter: bool = True,
) -> pd.DataFrame:
    temp_df = test_df.copy()
    temp_df["position"] = 0.0

    if use_regime_filter:
        regime_mask = (temp_df["spy_trend"] < 0) & (temp_df["qqq_trend"] < 0)
    else:
        regime_mask = pd.Series(True, index=temp_df.index)

    if use_vol_filter:
        daily_vol_threshold = temp_df.groupby("date")["volatility_20d"].transform(lambda x: x.quantile(0.55))
        vol_mask = temp_df["volatility_20d"] > daily_vol_threshold
    else:
        vol_mask = pd.Series(True, index=temp_df.index)

    eligible_mask = regime_mask & vol_mask
    MIN_SHORT_SIGNAL = -0.01

    for current_date, group in temp_df[eligible_mask].groupby("date"):
        if group.empty:
            continue

        worst = group.nsmallest(top_k, prediction_col)
        best = group.nlargest(top_k, prediction_col)

        if mode == "short_only":
            worst = worst[worst[prediction_col] <= MIN_SHORT_SIGNAL]
            if not worst.empty:
                signals = worst[prediction_col].abs()
                weights = signals / signals.sum()
                temp_df.loc[worst.index, "position"] = -weights.values

        elif mode == "long_short":
            if not worst.empty:
                short_weight = -0.5 / len(worst)
                temp_df.loc[worst.index, "position"] = short_weight

            if not best.empty:
                long_weight = 0.5 / len(best)
                temp_df.loc[best.index, "position"] = long_weight

        elif mode == "long_only":
            if not best.empty:
                long_weight = 1.0 / len(best)
                temp_df.loc[best.index, "position"] = long_weight

        else:
            raise ValueError(f"Unsupported mode: {mode}")

    temp_df["strategy_ret_1d"] = temp_df["position"] * temp_df["ret_1d"]
    temp_df["strategy_ret_3d"] = temp_df["position"] * temp_df["ret_3d"]
    temp_df["strategy_ret_5d"] = temp_df["position"] * temp_df["ret_5d"]
    temp_df["strategy_ret_selected_horizon"] = temp_df["position"] * temp_df[return_col]
    temp_df["executed_flag"] = np.where(
        temp_df["position"] < 0,
        "SHORT",
        np.where(temp_df["position"] > 0, "LONG", "NO_TRADE")
    )

    return temp_df


df = pd.read_csv("training_data.csv")
print("Dataset shape:", df.shape)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

feature_cols = [
    "close_to_sma20",
    "close_to_sma50",
    "close_to_sma200",
    "sma20_to_sma50",
    "ema12_to_ema26",
    "rsi_14",
    "macd",
    "macd_signal",
    "volatility_5d",
    "volatility_20d",
    "bb_width",
    "bb_position",
    "dist_to_bb_upper",
    "dist_to_bb_lower",
    "close_to_20d_high",
    "close_to_20d_low",
    "ret_1d_past",
    "ret_3d_past",
    "ret_5d_past",
    "ret_20d_past",
    "trend_strength",
    "vol_ratio_20d",
    "intraday_range_pct",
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
    "spy_vs_stock_ret_5d",
    "spy_vs_stock_ret_20d",
    "qqq_vs_stock_ret_5d",
    "qqq_vs_stock_ret_20d",
    "spy_vs_stock_trend",
    "qqq_vs_stock_trend",
    "volatility_vs_spy",
    "volatility_vs_qqq",
]

missing = [c for c in feature_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing feature columns: {missing}")

TARGET_COL = "ret_3d"
RETURN_COL = "ret_5d"
AGENT_MODE = "short_only"

X = df[feature_cols]
y = df[TARGET_COL]

split_idx = int(len(df) * 0.8)

X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

idx_test = df.index[split_idx:]

print("\nTrain size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

models = {
    "gb": GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42,
    ),
    "rf": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    ),
    "et": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    ),
    # "ada": AdaBoostRegressor(
    #     n_estimators=200,
    #     learning_rate=0.05,
    #     random_state=42,
    # ),
}

predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    print(f"Trained model: {name}")

pred_matrix = np.column_stack([predictions[name] for name in models.keys()])
pred_ret_3d = pred_matrix.mean(axis=1)

print("\n=== Regression Metrics ===")
print("MAE:", mean_absolute_error(y_test, pred_ret_3d))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred_ret_3d)))
print("R2:", r2_score(y_test, pred_ret_3d))

print("\n=== Individual Model Prediction Stats ===")
for name, preds in predictions.items():
    print(f"{name}: mean={preds.mean():.6f}, std={preds.std():.6f}, min={preds.min():.6f}, max={preds.max():.6f}")

test_df = pd.DataFrame(index=idx_test)
test_df["date"] = df.loc[idx_test, "date"].values
test_df["ticker"] = df.loc[idx_test, "ticker"].values
test_df["pred_ret_3d"] = pred_ret_3d
test_df["ret_1d"] = df.loc[idx_test, "ret_1d"].values
test_df["ret_3d"] = df.loc[idx_test, "ret_3d"].values
test_df["ret_5d"] = df.loc[idx_test, "ret_5d"].values
test_df["spy_trend"] = df.loc[idx_test, "spy_sma20_to_sma50"].values
test_df["qqq_trend"] = df.loc[idx_test, "qqq_sma20_to_sma50"].values
test_df["volatility_20d"] = df.loc[idx_test, "volatility_20d"].values

print("\n=== Predicted 3D Return Stats ===")
print(test_df["pred_ret_3d"].describe())

TOP_K = 1
agent_df = run_top_k_agent(
    test_df,
    prediction_col="pred_ret_3d",
    return_col=RETURN_COL,
    top_k=TOP_K,
    mode=AGENT_MODE,
    use_regime_filter=True,
    use_vol_filter=True,
)

regime_filter = (test_df["spy_trend"] < 0) & (test_df["qqq_trend"] < 0)
daily_vol_threshold = test_df.groupby("date")["volatility_20d"].transform(lambda x: x.quantile(0.60))
vol_filter = test_df["volatility_20d"] > daily_vol_threshold

print("\n=== Agent Setup ===")
print("TOP_K:", TOP_K)
print("AGENT_MODE:", AGENT_MODE)
print("Trade Rate:", (agent_df["position"] != 0).mean())
print("Sell Trade Rate:", (agent_df["position"] < 0).mean())
print("Long Trade Rate:", (agent_df["position"] > 0).mean())
print("Regime Filter Pass Rate:", regime_filter.mean())
print("Volatility Filter Pass Rate:", vol_filter.mean())

print("\n=== Strategy Return Means ===")
print(agent_df[["strategy_ret_1d", "strategy_ret_3d", "strategy_ret_5d"]].mean())

print("\n=== Returns by Executed Flag ===")
print(agent_df.groupby("executed_flag")[["ret_1d", "ret_3d", "ret_5d"]].mean())

executed = agent_df[agent_df["position"] != 0].copy()
if not executed.empty:
    print("\n=== Executed Trades Only ===")
    print(executed[["strategy_ret_1d", "strategy_ret_3d", "strategy_ret_5d"]].mean())

    print("\n=== Executed Trade Counts ===")
    print(executed["executed_flag"].value_counts())

    short_exec = executed[executed["position"] < 0]
    long_exec = executed[executed["position"] > 0]

    if not short_exec.empty:
        print("\nSHORT hit rate (ret_5d < 0):", (short_exec["ret_5d"] < 0).mean())
    if not long_exec.empty:
        print("LONG hit rate (ret_5d > 0):", (long_exec["ret_5d"] > 0).mean())

    print("Mean predicted 3D return on executed trades:", executed["pred_ret_3d"].mean())

    executed["cum_return_5d"] = (1 + executed["strategy_ret_5d"]).cumprod()
    running_max = executed["cum_return_5d"].cummax()
    drawdown = executed["cum_return_5d"] / running_max - 1

    print("\nFinal cumulative 5D return:", executed["cum_return_5d"].iloc[-1] - 1)
    print("Max drawdown:", drawdown.min())
else:
    print("\nNo executed trades.")

print("\n=== Daily Top-K Ranking Sweep (3D signal, 5D monetization) ===")
for top_k in [1, 2, 3, 5]:
    temp_df = run_top_k_agent(
        test_df,
        prediction_col="pred_ret_3d",
        return_col=RETURN_COL,
        top_k=top_k,
        mode=AGENT_MODE,
        use_regime_filter=True,
        use_vol_filter=True,
    )

    trade_rate = (temp_df["position"] != 0).mean()
    avg_ret = temp_df["strategy_ret_5d"].mean()
    executed_temp = temp_df[temp_df["position"] != 0]
    short_temp = executed_temp[executed_temp["position"] < 0]
    long_temp = executed_temp[executed_temp["position"] > 0]

    short_hit_rate = (short_temp["ret_5d"] < 0).mean() if not short_temp.empty else np.nan
    long_hit_rate = (long_temp["ret_5d"] > 0).mean() if not long_temp.empty else np.nan

    print(f"\nTOP_K: {top_k}")
    print("Trade Rate:", trade_rate)
    print("5D Return:", avg_ret)
    print("Short hit rate:", short_hit_rate)
    print("Long hit rate:", long_hit_rate)