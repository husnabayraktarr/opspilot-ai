
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/model_predictions.csv",
    parse_dates=["order_date"]
)

plt.figure(figsize=(12, 6))

plt.plot(
    df["order_date"],
    df["demand"],
    label="Actual demand",
    marker="o"
)

plt.plot(
    df["order_date"],
    df["predicted_demand"],
    label="Random Forest prediction",
    linestyle="--"
)

plt.plot(
    df["order_date"],
    df["baseline_demand"],
    label="Weekly baseline",
    alpha=0.5
)

plt.title("OpsPilot AI - Demand Forecasting")
plt.xlabel("Date")
plt.ylabel("Units sold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/forecast_evaluation.png",
    dpi=150
)

plt.show()
