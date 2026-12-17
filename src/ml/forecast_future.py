
import pandas as pd
import numpy as np
import joblib

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from build_features import FEATURES

HORIZON = 30
CATEGORY = "health_beauty"

df = pd.read_csv(
    "data/processed/ml_features.csv",
    parse_dates=["order_date"]
).sort_values("order_date")

model = joblib.load(
    "models/demand_forecast.joblib"
)


def recursive_forecast(model, history, days):

    history = history.copy()
    predictions = []

    for _ in range(days):

        next_date = (
            history.index[-1]
            + pd.Timedelta(days=1)
        )

        features = {
            "lag_1": history.iloc[-1],
            "lag_7": history.iloc[-7],
            "lag_14": history.iloc[-14],
            "lag_28": history.iloc[-28],
            "rolling_mean_7": history.tail(7).mean(),
            "rolling_mean_28": history.tail(28).mean(),
            "day_of_week": next_date.dayofweek,
            "month": next_date.month,
            "is_weekend": int(next_date.dayofweek >= 5)
        }

        X = pd.DataFrame([features])[FEATURES]

        prediction = max(
            0.0,
            float(model.predict(X)[0])
        )

        history.loc[next_date] = prediction

        predictions.append({
            "order_date": next_date,
            "category": CATEGORY,
            "predicted_demand": prediction
        })

    return pd.DataFrame(predictions)


# Evaluate a full 30-day forecast
# without using actual test-period demand.

train = df.iloc[:-HORIZON]
test = df.iloc[-HORIZON:]

train_history = train.set_index(
    "order_date"
)["demand"]

backtest = recursive_forecast(
    model,
    train_history,
    HORIZON
)

backtest["actual_demand"] = (
    test["demand"].to_numpy()
)

# Seasonal baseline repeats the last known week.
backtest["baseline_demand"] = np.resize(
    train_history.tail(7).to_numpy(),
    HORIZON
)

print("\n30-DAY RECURSIVE BACKTEST")

print("Model MAE:", round(
    mean_absolute_error(
        backtest["actual_demand"],
        backtest["predicted_demand"]
    ), 2
))

print("Baseline MAE:", round(
    mean_absolute_error(
        backtest["actual_demand"],
        backtest["baseline_demand"]
    ), 2
))

backtest.to_csv(
    "data/processed/recursive_backtest.csv",
    index=False
)

# Retrain using all available training history.

final_model = clone(model)

final_model.fit(
    df[FEATURES],
    df["demand"]
)

history = df.set_index(
    "order_date"
)["demand"]

forecast = recursive_forecast(
    final_model,
    history,
    HORIZON
)

forecast.to_csv(
    "data/processed/future_forecast.csv",
    index=False
)

joblib.dump(
    final_model,
    "models/demand_forecast_final.joblib"
)

print("\n30-DAY DEMAND FORECAST")
print(forecast.to_string(index=False))

print("\nTotal predicted demand:", round(
    forecast["predicted_demand"].sum()
))

print("\nForecast saved successfully.")
