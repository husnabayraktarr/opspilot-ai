
import math
from collections import Counter

from src.ai.tools import get_inventory_risk


VALID_RISK_LEVELS = {
    "LOW",
    "MEDIUM",
    "HIGH",
    "CRITICAL"
}

REQUIRED_FIELDS = {
    "category",
    "warehouse_id",
    "as_of_date",
    "current_stock",
    "forecast_30d",
    "lead_time_days",
    "reorder_point",
    "stockout_date",
    "risk_level",
    "recommended_order",
    "estimated_order_cost",
    "recommended_action",
    "inventory_source"
}

NUMERIC_FIELDS = {
    "current_stock",
    "forecast_30d",
    "lead_time_days",
    "reorder_point",
    "recommended_order",
    "estimated_order_cost"
}


# ==================================================
# 1. RETRIEVE AND VALIDATE INVENTORY DATA
# ==================================================

def load_inventory_records():

    records = get_inventory_risk()

    if not isinstance(records, list):
        raise ValueError(
            "Unexpected inventory data format."
        )

    if not records:
        raise ValueError(
            "Inventory data is unavailable."
        )

    seen = set()

    for record in records:

        if not isinstance(record, dict):
            raise ValueError(
                "Invalid inventory record."
            )

        missing = REQUIRED_FIELDS - record.keys()

        if missing:
            raise ValueError(
                f"Missing inventory fields: {missing}"
            )

        if record["risk_level"] not in VALID_RISK_LEVELS:
            raise ValueError(
                "Invalid inventory risk level."
            )

        for field in NUMERIC_FIELDS:

            value = record[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Invalid numeric field: {field}"
                )

        key = (
            record["category"],
            record["warehouse_id"],
            record["as_of_date"]
        )

        if key in seen:
            raise ValueError(
                "Duplicate inventory record."
            )

        seen.add(key)

    dates = {
        record["as_of_date"]
        for record in records
    }

    if len(dates) != 1:
        raise ValueError(
            "Inventory snapshot dates are inconsistent."
        )

    return records


# ==================================================
# 2. INVENTORY RISK ASSESSMENT
# ==================================================

def fetch_inventory_risk():

    records = load_inventory_records()

    return {
        "data_type": "historical_simulation",
        "currency": "BRL",
        "as_of_date": records[0]["as_of_date"],
        "total_records": len(records),
        "inventory": records
    }


# ==================================================
# 3. INVENTORY SUMMARY
# ==================================================

def fetch_inventory_summary():

    records = load_inventory_records()

    risk_counts = Counter(
        record["risk_level"]
        for record in records
    )

    total_stock = sum(
        record["current_stock"]
        for record in records
    )

    total_forecast = sum(
        record["forecast_30d"]
        for record in records
    )

    total_recommended_order = sum(
        record["recommended_order"]
        for record in records
    )

    total_estimated_cost = sum(
        record["estimated_order_cost"]
        for record in records
    )

    return {
        "data_type": "historical_simulation",
        "currency": "BRL",
        "as_of_date": records[0]["as_of_date"],
        "total_records": len(records),
        "total_current_stock": total_stock,
        "total_forecast_30d": round(
            total_forecast, 2
        ),
        "total_recommended_order": (
            total_recommended_order
        ),
        "total_estimated_order_cost": round(
            total_estimated_cost, 2
        ),
        "risk_distribution": {
            level: risk_counts.get(level, 0)
            for level in [
                "CRITICAL",
                "HIGH",
                "MEDIUM",
                "LOW"
            ]
        },
        "requires_attention": (
            risk_counts.get("HIGH", 0)
            + risk_counts.get("CRITICAL", 0)
        )
    }


# ==================================================
# 4. REPLENISHMENT RECOMMENDATIONS
# ==================================================

def fetch_inventory_recommendations():

    records = load_inventory_records()

    recommendations = []

    for record in records:

        if record["recommended_order"] <= 0:
            continue

        recommendations.append({
            "category": record["category"],
            "warehouse_id": record["warehouse_id"],
            "current_stock": record["current_stock"],
            "risk_level": record["risk_level"],
            "projected_stockout": record["stockout_date"],
            "recommended_order": record["recommended_order"],
            "estimated_order_cost": record[
                "estimated_order_cost"
            ],
            "recommended_action": record[
                "recommended_action"
            ],
            "execution_status": "not_executed"
        })

    priority = {
        "CRITICAL": 0,
        "HIGH": 1,
        "MEDIUM": 2,
        "LOW": 3
    }

    recommendations.sort(
        key=lambda record: priority[
            record["risk_level"]
        ]
    )

    return {
        "data_type": "historical_simulation",
        "currency": "BRL",
        "as_of_date": records[0]["as_of_date"],
        "advisory_only": True,
        "purchase_execution_allowed": False,
        "total_recommendations": len(recommendations),
        "recommendations": recommendations
    }
