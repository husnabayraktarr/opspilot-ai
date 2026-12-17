
import json

from datetime import datetime, timezone

from src.mlops.retraining_config import (
    MONITORING_REPORT,
    RETRAINING_DIR,
    DECISION_PATH,
    HISTORY_PATH,
    MIN_CRITICAL_FEATURES,
    DEMAND_FEATURES,
    CALENDAR_FEATURES,
    AUTO_PROMOTION
)


def load_monitoring_report():

    if not MONITORING_REPORT.exists():
        raise FileNotFoundError(
            "Monitoring report not found. "
            "Run monitor_model first."
        )

    with MONITORING_REPORT.open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def evaluate_retraining(report):

    quality_checks = report["data_quality"]

    quality_passed = (
        bool(quality_checks)
        and all(
            value is True
            for value in quality_checks.values()
        )
    )

    critical_demand_features = [
        row["feature"]
        for row in report["feature_drift"]
        if (
            row["feature"] in DEMAND_FEATURES
            and row["status"] == "CRITICAL"
        )
    ]

    critical_calendar_features = [
        row["feature"]
        for row in report["feature_drift"]
        if (
            row["feature"] in CALENDAR_FEATURES
            and row["status"] == "CRITICAL"
        )
    ]

    prediction_critical = (
        report["prediction_drift"]["status"]
        == "CRITICAL"
    )

    critical_performance = [
        row
        for row in report["performance_monitoring"]
        if row["status"] == "CRITICAL"
    ]

    reasons = []

    if not quality_passed:

        decision = "BLOCKED"

        reasons.append(
            "Data quality checks failed."
        )

    elif (
        len(critical_demand_features)
        >= MIN_CRITICAL_FEATURES
        or critical_performance
    ):

        decision = "RETRAINING_RECOMMENDED"

        if (
            len(critical_demand_features)
            >= MIN_CRITICAL_FEATURES
        ):

            reasons.append(
                f"{len(critical_demand_features)} "
                "demand-related features show "
                "critical drift."
            )

        if critical_performance:

            reasons.append(
                "Critical historical performance "
                "alerts detected."
            )

    elif (
        prediction_critical
        or critical_demand_features
        or report["overall_status"]
        in ["WARNING", "CRITICAL"]
    ):

        decision = "INVESTIGATE"

        reasons.append(
            "Monitoring alerts require review."
        )

    else:

        decision = "CONTINUE_MONITORING"

        reasons.append(
            "No actionable critical drift "
            "or performance degradation."
        )

    if prediction_critical:

        reasons.append(
            "Critical prediction drift detected."
        )

    if critical_calendar_features:

        reasons.append(
            "Calendar drift excluded from "
            "independent retraining triggers."
        )

    return {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "monitoring_timestamp": report["timestamp"],

        "model_name": report["model_name"],

        "champion_version": report["model_version"],

        "monitoring_mode": report["monitoring_mode"],

        "data_quality_passed": quality_passed,

        "critical_demand_features": (
            critical_demand_features
        ),

        "critical_calendar_features": (
            critical_calendar_features
        ),

        "critical_demand_feature_count": len(
            critical_demand_features
        ),

        "prediction_drift_critical": (
            prediction_critical
        ),

        "critical_performance_alerts": (
            critical_performance
        ),

        "live_performance_available": (
            report["live_performance_available"]
        ),

        "decision": decision,

        "reasons": reasons,

        "automatic_promotion": AUTO_PROMOTION,

        "champion_modified": False
    }


def save_decision(result):

    RETRAINING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with DECISION_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            allow_nan=False
        )

    with HISTORY_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                result,
                allow_nan=False
            ) + "\n"
        )


def main():

    report = load_monitoring_report()

    result = evaluate_retraining(report)

    save_decision(result)

    print("\nOPSPILOT RETRAINING DECISION")
    print("=" * 65)

    print(
        "Champion version:",
        result["champion_version"]
    )

    print(
        "Monitoring mode:",
        result["monitoring_mode"]
    )

    print(
        "Data quality passed:",
        result["data_quality_passed"]
    )

    print(
        "Critical demand features:",
        result["critical_demand_feature_count"]
    )

    print(
        "Prediction drift critical:",
        result["prediction_drift_critical"]
    )

    print("\nCRITICAL DEMAND FEATURES")
    print("-" * 65)

    for feature in result[
        "critical_demand_features"
    ]:

        print("-", feature)

    print("\nDECISION:", result["decision"])

    print("\nREASONS")
    print("-" * 65)

    for reason in result["reasons"]:

        print("-", reason)

    print(
        "\nAutomatic promotion:",
        result["automatic_promotion"]
    )

    print(
        "Champion modified:",
        result["champion_modified"]
    )

    print(
        "\nDecision saved:",
        DECISION_PATH
    )


if __name__ == "__main__":
    main()
