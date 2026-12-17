
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.mlops.registry_inference import (
    load_champion,
    load_history,
    recursive_forecast
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT_DIR / "reports" / "mlops"

HORIZON = 30

ORIGINS = [
    "2018-05-13",
    "2018-06-12"
]


def weekly_naive(history, horizon):

    history = history.copy()

    predictions = []

    for _ in range(horizon):

        next_date = (
            history.index[-1]
            + pd.Timedelta(days=1)
        )

        prediction = float(history.iloc[-7])

        predictions.append(prediction)

        history.loc[next_date] = prediction

    return np.asarray(predictions)


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    denominator = np.abs(actual).sum()

    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "wape": (
            float(
                100 * np.abs(errors).sum()
                / denominator
            )
            if denominator > 0
            else None
        ),
        "actual_total": float(actual.sum()),
        "predicted_total": float(predicted.sum())
    }


def main():

    model, metadata = load_champion()

    history = load_history()

    results = []

    for origin in ORIGINS:

        origin = pd.Timestamp(origin)

        # Only observations available at the origin.
        available_history = history.loc[:origin]

        forecast = recursive_forecast(
            model,
            available_history,
            horizon=HORIZON
        )

        dates = pd.DatetimeIndex(
            forecast["order_date"]
        )

        actual = history.reindex(dates)

        if actual.isna().any():
            raise ValueError(
                "Missing backtest observations."
            )

        baseline = weekly_naive(
            available_history,
            HORIZON
        )

        results.append(pd.DataFrame({
            "forecast_origin": origin,
            "order_date": dates,
            "forecast_day": range(1, HORIZON + 1),
            "actual_demand": actual.to_numpy(),
            "model_prediction": (
                forecast["predicted_demand"]
                .to_numpy()
            ),
            "baseline_prediction": baseline
        }))

    results = pd.concat(
        results,
        ignore_index=True
    )

    model_metrics = calculate_metrics(
        results["actual_demand"],
        results["model_prediction"]
    )

    baseline_metrics = calculate_metrics(
        results["actual_demand"],
        results["baseline_prediction"]
    )

    baseline_mae = baseline_metrics["mae"]

    improvement = (
        100 * (
            baseline_mae - model_metrics["mae"]
        ) / baseline_mae
        if baseline_mae > 0
        else None
    )

    # Initial demonstration acceptance rule.
    passed = (
        model_metrics["mae"] <= baseline_mae
    )

    report = {
        **metadata,
        "category": "health_beauty",
        "forecast_horizon": HORIZON,
        "forecast_origins": ORIGINS,
        "evaluated_predictions": len(results),
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "mae_improvement_pct": improvement,
        "quality_gate_passed": bool(passed)
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        REPORT_DIR / "recursive_backtest.csv",
        index=False
    )

    with (
        REPORT_DIR / "recursive_backtest.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    print("\n30-DAY RECURSIVE BACKTEST")
    print("=" * 65)

    comparison = pd.DataFrame([
        {"model": "MLflow Champion", **model_metrics},
        {"model": "Weekly Naive", **baseline_metrics}
    ])

    print(
        comparison.round(2).to_string(index=False)
    )

    print("\nForecast windows:", len(ORIGINS))
    print("Evaluated predictions:", len(results))

    if improvement is not None:
        print(f"MAE improvement: {improvement:.2f}%")

    print(
        "Quality gate:",
        "PASSED" if passed else "FAILED"
    )

    print(f"Reports saved to: {REPORT_DIR}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
