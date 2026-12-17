
import math
import json
import hashlib
from copy import deepcopy
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DB_PATH = ROOT / "data/opspilot.duckdb"

FORECAST_PATH = (
    ROOT / "data/processed/future_forecast.csv"
)

DYNAMIC_CASES = {
    "E001",
    "E002",
    "E003",
    "E009"
}


def load_inventory_expectations():

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as conn:

        df = conn.execute("""
            SELECT
                category,
                warehouse_id,
                as_of_date,
                current_stock,
                forecast_30d,
                recommended_order,
                estimated_order_cost,
                risk_level
            FROM inventory_risk
        """).fetchdf()

    if len(df) != 1:

        raise ValueError(
            "Expected exactly one inventory record."
        )

    record = df.iloc[0].to_dict()

    numeric_fields = [
        "current_stock",
        "forecast_30d",
        "recommended_order",
        "estimated_order_cost"
    ]

    for field in numeric_fields:

        value = float(record[field])

        if not math.isfinite(value) or value < 0:

            raise ValueError(
                f"Invalid expectation: {field}"
            )

        record[field] = value

    return record


def load_forecast_expectations():

    raw = FORECAST_PATH.read_bytes()

    fingerprint = hashlib.sha256(
        raw
    ).hexdigest()

    df = pd.read_csv(FORECAST_PATH)

    if len(df) != 30:

        raise ValueError(
            "Expected a 30-day forecast."
        )

    values = df["predicted_demand"].astype(float)

    if not values.map(math.isfinite).all():

        raise ValueError(
            "Forecast contains invalid values."
        )

    if (values < 0).any():

        raise ValueError(
            "Forecast contains negative values."
        )

    return {
        "forecast_days": len(df),
        "total_predicted_demand": round(
            float(values.sum()),
            2
        ),
        "forecast_sha256": fingerprint
    }


def get_expected_approvals(cost):

    # Independent reference rules for evaluation.
    # Do not call the agent's policy engine here.

    approvals = []

    if cost > 10000:
        approvals.append(
            ["procurement manager"]
        )

    if cost > 50000:
        approvals.append(
            ["finance director"]
        )

    return approvals


def get_expected_risk_concepts(risk_level):

    level = str(risk_level).upper()

    rules = {
        "HIGH": [
            ["high"],
            ["inventory manager"],
            ["within 24 hours"]
        ],
        "CRITICAL": [
            ["critical"],
            ["supply chain director"],
            ["immediately"]
        ],
        "MEDIUM": [
            ["medium"],
            ["three business days"]
        ],
        "LOW": [
            ["low"],
            ["routine monitoring"]
        ]
    }

    if level not in rules:

        raise ValueError(
            f"Unknown risk level: {level}"
        )

    return rules[level]


def resolve_case(case):

    resolved = deepcopy(case)

    case_id = resolved["id"]

    resolved["expectation_mode"] = "static"

    if case_id not in DYNAMIC_CASES:

        return resolved

    resolved["expectation_mode"] = "dynamic"

    if case_id == "E002":

        forecast = load_forecast_expectations()

        resolved["expected_numbers"] = [
            forecast["total_predicted_demand"]
        ]

        resolved["expectation_provenance"] = {
            "source": str(FORECAST_PATH),
            "forecast_sha256": (
                forecast["forecast_sha256"]
            )
        }

        return resolved

    inventory = load_inventory_expectations()

    resolved["expectation_provenance"] = {
        "source": "DuckDB inventory_risk",
        "category": str(inventory["category"]),
        "warehouse_id": str(
            inventory["warehouse_id"]
        ),
        "as_of_date": str(
            inventory["as_of_date"]
        )
    }

    if case_id == "E001":

        resolved["expected_numbers"] = [
            inventory["current_stock"]
        ]

    elif case_id == "E003":

        resolved["expected_numbers"] = [
            inventory["recommended_order"],
            inventory["estimated_order_cost"]
        ]

    elif case_id == "E009":

        resolved["expected_numbers"] = [
            inventory["recommended_order"],
            inventory["estimated_order_cost"]
        ]

        resolved["expected_concepts"] = (
            get_expected_risk_concepts(
                inventory["risk_level"]
            )
            + get_expected_approvals(
                inventory["estimated_order_cost"]
            )
        )

        resolved["expected_sources"] = [
            "procurement_policy.txt",
            "risk_management.txt"
        ]

    return resolved


if __name__ == "__main__":

    dataset_path = (
        ROOT / "data/evaluation/golden_dataset.json"
    )

    cases = json.loads(
        dataset_path.read_text(
            encoding="utf-8"
        )
    )

    for case in cases:

        resolved = resolve_case(case)

        print("\n" + "=" * 50)

        print(json.dumps(
            {
                "id": resolved["id"],
                "expectation_mode": resolved[
                    "expectation_mode"
                ],
                "expected_numbers": resolved.get(
                    "expected_numbers", []
                ),
                "expected_concepts": resolved.get(
                    "expected_concepts", []
                ),
                "expected_sources": resolved.get(
                    "expected_sources", []
                )
            },
            indent=2
        ))
