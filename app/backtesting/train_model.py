import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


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
    "bb_width",
    "bb_position",
    "dist_to_bb_upper",
    "dist_to_bb_lower",
    "rsi_14",
    "macd",
    "macd_signal",
    "ret_5d_past",
    "ret_20d_past",
    "volatility_20d",
    "trend_strength",
    "vol_ratio_20d",
    "spy_ret_5d_past",
    "spy_ret_20d_past",
    "spy_volatility_20d",
    "spy_trend_strength",
    "qqq_ret_5d_past",
    "qqq_ret_20d_past",
    "qqq_volatility_20d",
    "qqq_trend_strength",
]

X = df[feature_cols]
y = df["target_code"]  # -1 (SELL), 0 (HOLD), 1 (BUY)

split_idx = int(len(df) * 0.8)

X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

idx_train = df.index[:split_idx]
idx_test = df.index[split_idx:]

print("\nTrain size:", X_train.shape[0])
print("Test size:", X_test.shape[0])

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train, y_train)

print("\n=== Feature Importance ===")
importances = model.feature_importances_
for f, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
    print(f"{f}: {round(imp, 4)}")

probs = model.predict_proba(X_test)
y_pred = model.predict(X_test)

# confidence = max probability per row
confidence = probs.max(axis=1)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

test_df = pd.DataFrame(index=idx_test)
test_df["actual"] = y_test.values if hasattr(y_test, "values") else y_test
test_df["predicted"] = y_pred
test_df["confidence"] = confidence

test_df = test_df.merge(
    df[["ret_1d", "ret_3d", "ret_5d"]],
    left_index=True,
    right_index=True,
)


CONF_THRESHOLD = 0.0
test_df["take_trade"] = True

test_df["position"] = np.where(test_df["take_trade"], test_df["predicted"], 0)

print("\n=== Confidence Stats ===")
print(test_df["confidence"].describe())
print("\nTrade Rate:", test_df["take_trade"].mean())

test_df["strategy_ret_1d"] = test_df["position"] * test_df["ret_1d"]
test_df["strategy_ret_3d"] = test_df["position"] * test_df["ret_3d"]
test_df["strategy_ret_5d"] = test_df["position"] * test_df["ret_5d"]

print("\n=== Strategy Return Means ===")
print(test_df[["strategy_ret_1d", "strategy_ret_3d", "strategy_ret_5d"]].mean())

print("\n=== Returns by Prediction ===")
print(test_df.groupby("predicted")[["ret_1d", "ret_3d", "ret_5d"]].mean())

"""print("\n=== Threshold Sweep ===")

for t in [0.35, 0.4, 0.45, 0.5, 0.55]:
    temp_df = test_df.copy()

    temp_df["position"] = np.where(
        temp_df["confidence"] > t,
        temp_df["predicted"],
        0
    )

    temp_df["strategy_ret_5d"] = temp_df["position"] * temp_df["ret_5d"]

    print(f"\nThreshold: {t}")
    print("Trade Rate:", (temp_df["confidence"] > t).mean())
    print("5D Return:", temp_df["strategy_ret_5d"].mean())"""