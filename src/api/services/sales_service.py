
from src.ai.tools import (
    get_sales_metrics,
    get_top_categories
)


# ==================================================
# 1. OVERALL SALES METRICS
# ==================================================

def fetch_sales_metrics():

    results = get_sales_metrics()

    if not isinstance(results, list):
        raise ValueError(
            "Unexpected sales metrics format."
        )

    if not results:
        raise ValueError(
            "Sales metrics are unavailable."
        )

    metrics = results[0]

    required_fields = {
        "total_orders",
        "units_sold",
        "merchandise_sales_brl"
    }

    if not required_fields.issubset(metrics):
        raise ValueError(
            "Sales metrics schema is invalid."
        )

    if any(
        metrics[field] is None
        for field in required_fields
    ):
        raise ValueError(
            "Sales metrics contain missing values."
        )

    return {
        "currency": "BRL",
        "data_type": "historical",
        "metrics": metrics
    }


# ==================================================
# 2. TOP PRODUCT CATEGORIES
# ==================================================

def fetch_top_categories():

    results = get_top_categories()

    if not isinstance(results, list):
        raise ValueError(
            "Unexpected category data format."
        )

    required_fields = {
        "category",
        "units_sold",
        "sales_brl"
    }

    for record in results:

        if not required_fields.issubset(record):
            raise ValueError(
                "Category data schema is invalid."
            )

    return {
        "currency": "BRL",
        "data_type": "historical",
        "ranking_metric": "sales_brl",
        "total_categories": len(results),
        "categories": results
    }
