
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from build_features import FEATURES


df = pd.read_csv(
    "data/processed/ml_features.csv",
    parse_dates=["order_date"]
)

df = df.sort_values("order_date")

# Reserve the final 30 days for testing
train = df.iloc[:-30]
test = df.iloc[-30:]

X_train = train[FEATURES]
y_train = train["demand"]

X_test = test[FEATURES]
y_test = test["demand"]

# Train the model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Baseline: demand from the same day last week
baseline = test["lag_7"]

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

baseline_mae = mean_absolute_error(
    y_test, baseline
)

wape = (
    np.abs(y_test - predictions).sum()
    / y_test.abs().sum()
) * 100

print("\nMODEL TRAINING COMPLETED")

print("Training records:", len(train))
print("Testing records:", len(test))

print("\nMODEL EVALUATION")
print(f"Baseline MAE: {baseline_mae:.2f}")
print(f"Random Forest MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")

# Save evaluation results
results = test[["order_date", "demand"]].copy()

results["predicted_demand"] = predictions
results["baseline_demand"] = baseline

results.to_csv(
    "data/processed/model_predictions.csv",
    index=False
)

# Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/demand_forecast.joblib"
)

print("\nModel saved successfully.")
