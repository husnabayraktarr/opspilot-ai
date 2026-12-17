
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.ml.build_features import FEATURES

from src.mlops.registry_inference import (
    load_champion,
    recursive_forecast,
    TRACKING_URI,
    CATEGORY
)

from src.mlops.backtest_forecast import (
    weekly_naive,
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data" / "processed"
    / "retraining_features.csv"
)

HISTORY_PATH = (
    ROOT / "data" / "processed"
    / "daily_demand.csv"
)

REPORT_DIR = (
    ROOT / "reports" / "retraining"
)

EXPERIMENT_NAME = (
    "OpsPilot-Challenger-Retraining"
)

HORIZON = 30

ORIGINS = [
    "2018-05-13",
    "2018-06-12",
    "2018-07-12"
]

HISTORY_START = "2017-01-01"
HISTORY_END = "2018-08-11"

RANDOM_STATE = 42

# Experimental acceptance thresholds.
MIN_MAE_IMPROVEMENT = 5.0
MAX_WAPE = 35.0
MAX_RMSE = 10.0


def read_json(path):

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_data():

    report = read_json(
        REPORT_DIR / "dataset_report.json"
    )

    if file_hash(FEATURE_PATH) != report["dataset_sha256"]:
        raise ValueError(
            "Retraining dataset fingerprint mismatch."
        )

    if file_hash(HISTORY_PATH) != report["source_sha256"]:
        raise ValueError(
            "Source dataset fingerprint mismatch."
        )

    features = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["order_date"]
    ).set_index("order_date").sort_index()

    if features.index.has_duplicates:
        raise ValueError(
            "Duplicate feature dates detected."
        )

    if not np.isfinite(
        features[FEATURES + ["demand"]]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite training values."
        )

    raw = pd.read_csv(
        HISTORY_PATH,
        parse_dates=["order_date"]
    )

    raw = raw[
        (raw["category"] == CATEGORY)
        & raw["order_date"].between(
            HISTORY_START,
            HISTORY_END
        )
    ]

    if raw.empty:
        raise ValueError("No historical demand.")

    if not np.isfinite(raw["demand"]).all():
        raise ValueError("Invalid historical demand.")

    if (raw["demand"] < 0).any():
        raise ValueError("Negative historical demand.")

    history = (
        raw.groupby("order_date")["demand"]
        .sum()
        .sort_index()
    )

    calendar = pd.date_range(
        HISTORY_START,
        HISTORY_END,
        freq="D"
    )

    history = history.reindex(
        calendar,
        fill_value=0
    ).astype(float)

    history.index.name = "order_date"

    if not np.allclose(
        features["demand"],
        history.reindex(features.index),
        rtol=0,
        atol=1e-9
    ):
        raise ValueError(
            "Feature targets do not match history."
        )

    return features, history, report


def model_factories():

    return {
        "Linear_Regression": lambda: (
            LinearRegression()
        ),

        "Random_Forest": lambda: (
            RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        ),

        "Gradient_Boosting": lambda: (
            GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE
            )
        )
    }


def evaluate_strategy(
    strategy,
    features,
    history,
    champion,
    factory=None
):

    results = []

    for origin_text in ORIGINS:

        origin = pd.Timestamp(origin_text)

        available_history = (
            history.loc[:origin].copy()
        )

        evaluation_dates = pd.date_range(
            origin + pd.Timedelta(days=1),
            periods=HORIZON,
            freq="D"
        )

        actual = history.reindex(
            evaluation_dates
        )

        if actual.isna().any():
            raise ValueError(
                "Missing evaluation observations."
            )

        training_rows = 0

        if strategy == "Frozen_Champion":

            forecast = recursive_forecast(
                champion,
                available_history,
                horizon=HORIZON
            )

            predictions = forecast[
                "predicted_demand"
            ].to_numpy()

        elif strategy == "Weekly_Naive":

            predictions = weekly_naive(
                available_history,
                HORIZON
            )

        else:

            train = features.loc[:origin].copy()

            if train.empty:
                raise ValueError(
                    "Empty training window."
                )

            if train.index.max() >= evaluation_dates.min():
                raise ValueError(
                    "Training leakage detected."
                )

            model = factory()

            model.fit(
                train[FEATURES],
                train["demand"]
            )

            training_rows = len(train)

            forecast = recursive_forecast(
                model,
                available_history,
                horizon=HORIZON
            )

            predictions = forecast[
                "predicted_demand"
            ].to_numpy()

        if len(predictions) != HORIZON:
            raise ValueError(
                "Incorrect prediction count."
            )

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Non-finite predictions."
            )

        if (predictions < 0).any():
            raise ValueError(
                "Negative predictions."
            )

        metrics = calculate_metrics(
            actual.to_numpy(),
            predictions
        )

        print(
            f"{strategy:22s} | "
            f"Origin: {origin_text} | "
            f"Train rows: {training_rows:3d} | "
            f"MAE: {metrics['mae']:.4f}"
        )

        results.append(pd.DataFrame({
            "strategy": strategy,
            "forecast_origin": origin_text,
            "order_date": evaluation_dates,
            "forecast_day": range(1, HORIZON + 1),
            "training_rows": training_rows,
            "actual_demand": actual.to_numpy(),
            "predicted_demand": predictions
        }))

    return pd.concat(
        results,
        ignore_index=True
    )


def summarize_predictions(predictions):

    metrics = calculate_metrics(
        predictions["actual_demand"],
        predictions["predicted_demand"]
    )

    return {
        "strategy": predictions["strategy"].iloc[0],
        "evaluated_predictions": len(predictions),
        **metrics
    }


def evaluate_quality(
    challenger,
    champion,
    baseline
):

    champion_mae = float(champion["mae"])

    improvement = (
        100 * (
            champion_mae - challenger["mae"]
        ) / champion_mae
        if champion_mae > 0
        else 0.0
    )

    checks = {
        "minimum_mae_improvement": bool(
            improvement >= MIN_MAE_IMPROVEMENT
        ),

        "beats_weekly_naive": bool(
            challenger["mae"] < baseline["mae"]
        ),

        "wape_threshold": bool(
            challenger["wape"] is not None
            and challenger["wape"] <= MAX_WAPE
        ),

        "rmse_threshold": bool(
            challenger["rmse"] <= MAX_RMSE
        ),

        "prediction_count": bool(
            challenger["evaluated_predictions"]
            == len(ORIGINS) * HORIZON
        )
    }

    return {
        "strategy": challenger["strategy"],
        "mae_improvement_pct": float(improvement),
        "checks": checks,
        "passed": all(checks.values())
    }


def main():

    decision = read_json(
        REPORT_DIR / "retraining_decision.json"
    )

    if decision["decision"] != "RETRAINING_RECOMMENDED":

        print("Retraining not authorized by decision.")
        return

    if not decision["data_quality_passed"]:
        raise RuntimeError("Data quality gate failed.")

    features, history, dataset_report = load_data()

    champion, metadata = load_champion()

    if str(decision["champion_version"]) != str(
        metadata["model_version"]
    ):
        raise RuntimeError(
            "Champion changed after monitoring. "
            "Run monitoring and decision again."
        )

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    factories = model_factories()

    strategies = {
        "Frozen_Champion": None,
        "Weekly_Naive": None,
        **factories
    }

    all_predictions = []
    summaries = []

    print("\nWALK-FORWARD CHALLENGER EVALUATION")
    print("=" * 85)

    with mlflow.start_run(
        run_name="Walk_Forward_Comparison"
    ) as parent_run:

        mlflow.log_params({
            "champion_version": metadata["model_version"],
            "champion_run_id": metadata["run_id"],
            "category": CATEGORY,
            "forecast_horizon": HORIZON,
            "fold_count": len(ORIGINS),
            "forecast_origins": ",".join(ORIGINS),
            "dataset_sha256": dataset_report["dataset_sha256"],
            "evaluation_mode": "historical_replay",
            "automatic_promotion": False
        })

        mlflow.log_artifact(
            str(REPORT_DIR / "dataset_report.json")
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "retraining_decision.json")
        )

        for strategy, factory in strategies.items():

            with mlflow.start_run(
                run_name=strategy,
                nested=True
            ) as child_run:

                mlflow.log_params({
                    "strategy": strategy,
                    "forecast_horizon": HORIZON,
                    "fold_count": len(ORIGINS),
                    "dataset_sha256": dataset_report[
                        "dataset_sha256"
                    ]
                })

                if factory is not None:

                    mlflow.log_params(
                        factory().get_params()
                    )

                predictions = evaluate_strategy(
                    strategy,
                    features,
                    history,
                    champion,
                    factory
                )

                summary = summarize_predictions(
                    predictions
                )

                summary["run_id"] = (
                    child_run.info.run_id
                )

                mlflow.log_metrics({
                    key: float(value)
                    for key, value in summary.items()
                    if key in [
                        "mae",
                        "rmse",
                        "wape",
                        "actual_total",
                        "predicted_total"
                    ]
                    and value is not None
                })

                for origin, fold in predictions.groupby(
                    "forecast_origin"
                ):

                    fold_metrics = calculate_metrics(
                        fold["actual_demand"],
                        fold["predicted_demand"]
                    )

                    for metric in ["mae", "rmse", "wape"]:

                        value = fold_metrics[metric]

                        if value is not None:

                            mlflow.log_metric(
                                f"{origin}_{metric}",
                                float(value)
                            )

                artifact_path = (
                    REPORT_DIR
                    / f"{strategy}_predictions.csv"
                )

                predictions.to_csv(
                    artifact_path,
                    index=False
                )

                mlflow.log_artifact(
                    str(artifact_path)
                )

                all_predictions.append(predictions)
                summaries.append(summary)

        comparison = pd.DataFrame(
            summaries
        ).sort_values("mae")

        champion_result = next(
            row for row in summaries
            if row["strategy"] == "Frozen_Champion"
        )

        baseline_result = next(
            row for row in summaries
            if row["strategy"] == "Weekly_Naive"
        )

        challenger_results = [
            row for row in summaries
            if row["strategy"] in factories
        ]

        quality_results = [
            evaluate_quality(
                row,
                champion_result,
                baseline_result
            )
            for row in challenger_results
        ]

        approved = [
            result["strategy"]
            for result in quality_results
            if result["passed"]
        ]

        eligible = [
            row for row in challenger_results
            if row["strategy"] in approved
        ]

        best = (
            min(
                eligible,
                key=lambda row: row["mae"]
            )
            if eligible
            else None
        )

        report = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "experiment_name": EXPERIMENT_NAME,

            "parent_run_id": (
                parent_run.info.run_id
            ),

            "champion": metadata,

            "dataset_sha256": dataset_report[
                "dataset_sha256"
            ],

            "evaluation_mode": "historical_replay",

            "forecast_origins": ORIGINS,

            "forecast_horizon": HORIZON,

            "comparison": summaries,

            "quality_gates": quality_results,

            "selected_strategy": (
                best["strategy"]
                if best is not None
                else None
            ),

            "decision": (
                "CHALLENGER_ELIGIBLE_FOR_VALIDATION"
                if best is not None
                else "KEEP_CHAMPION"
            ),

            "automatic_promotion": False,

            "registry_modified": False,

            "limitations": [
                "Historical evaluation windows overlap "
                "previously evaluated observations.",

                "Walk-forward results evaluate a retraining "
                "strategy, not one final fitted model.",

                "No independent production validation."
            ]
        }

        comparison.to_csv(
            REPORT_DIR / "challenger_comparison.csv",
            index=False
        )

        pd.concat(
            all_predictions,
            ignore_index=True
        ).to_csv(
            REPORT_DIR / "walk_forward_predictions.csv",
            index=False
        )

        with (
            REPORT_DIR / "challenger_report.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                report,
                file,
                indent=2,
                allow_nan=False
            )

        for filename in [
            "challenger_comparison.csv",
            "walk_forward_predictions.csv",
            "challenger_report.json"
        ]:

            mlflow.log_artifact(
                str(REPORT_DIR / filename)
            )

        mlflow.set_tags({
            "retraining_decision": report["decision"],
            "selected_strategy": (
                report["selected_strategy"]
                or "none"
            ),
            "registry_modified": "false"
        })

    print("\nMODEL COMPARISON")
    print("=" * 85)

    print(
        comparison[[
            "strategy",
            "mae",
            "rmse",
            "wape",
            "evaluated_predictions"
        ]].round(4).to_string(index=False)
    )

    print("\nCHALLENGER QUALITY GATES")
    print("=" * 85)

    for result in quality_results:

        print(
            f"\n{result['strategy']}"
        )

        print(
            f"MAE improvement: "
            f"{result['mae_improvement_pct']:.2f}%"
        )

        for name, passed in result["checks"].items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

        print(
            "Overall:",
            "PASSED" if result["passed"] else "FAILED"
        )

    print("\nFINAL RETRAINING DECISION")
    print("=" * 85)

    print("Decision:", report["decision"])

    print(
        "Selected strategy:",
        report["selected_strategy"]
    )

    print(
        "Champion version:",
        metadata["model_version"]
    )

    print("Registry modified: False")

    print("Automatic promotion: False")

    print("Reports saved:", REPORT_DIR)


if __name__ == "__main__":
    main()
