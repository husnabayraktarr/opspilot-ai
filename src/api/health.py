import os

import logging
from pathlib import Path
from datetime import datetime, timezone

import duckdb
import httpx
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DB_PATH = ROOT / "data/opspilot.duckdb"

FORECAST_PATH = (
    ROOT / "data/processed/future_forecast.csv"
)

POLICY_DIR = ROOT / "docs/knowledge_base"

MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

MODEL_NAME = "OpsPilot-Demand-Forecast"

LLM_NAME = "qwen2.5:3b"

logger = logging.getLogger(__name__)


# ==================================================
# 1. DATABASE CHECK
# ==================================================

def check_database():

    if not DB_PATH.is_file():
        raise FileNotFoundError("Database is missing.")

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as conn:

        for table in [
            "fact_sales",
            "inventory_risk"
        ]:

            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            if count == 0:
                raise ValueError(
                    f"{table} is empty."
                )

    return "Database and required tables available."


# ==================================================
# 2. FORECAST CHECK
# ==================================================

def check_forecast():

    if not FORECAST_PATH.is_file():
        raise FileNotFoundError(
            "Published forecast is missing."
        )

    df = pd.read_csv(FORECAST_PATH)

    required_columns = {
        "category",
        "order_date",
        "predicted_demand"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Forecast schema is invalid."
        )

    if len(df) != 30:
        raise ValueError(
            "Expected a 30-day forecast."
        )

    values = pd.to_numeric(
        df["predicted_demand"],
        errors="raise"
    )

    if (
        values.isna().any()
        or values.isin(
            [float("inf"), float("-inf")]
        ).any()
        or (values < 0).any()
    ):
        raise ValueError(
            "Forecast contains invalid predictions."
        )

    return "Published 30-day forecast available."


# ==================================================
# 3. MLFLOW CHECK
# ==================================================

def check_mlflow():

    response = httpx.get(
        f"{MLFLOW_URL}/api/2.0/mlflow/"
        "registered-models/alias",
        params={
            "name": MODEL_NAME,
            "alias": "champion"
        },
        timeout=5.0
    )

    response.raise_for_status()

    model_version = response.json().get(
        "model_version", {}
    )

    if model_version.get("status") != "READY":
        raise ValueError(
            "Champion model is not ready."
        )

    return (
        "Champion model available: version "
        f"{model_version['version']}"
    )


# ==================================================
# 4. OLLAMA CHECK
# ==================================================

def check_ollama():

    response = httpx.get(
        f"{OLLAMA_URL}/api/tags",
        timeout=5.0
    )

    response.raise_for_status()

    models = response.json().get("models", [])

    names = [
        model.get("name")
        for model in models
    ]

    if LLM_NAME not in names:
        raise ValueError(
            "Required LLM is not installed."
        )

    return f"Required LLM available: {LLM_NAME}"


# ==================================================
# 5. KNOWLEDGE RETRIEVAL CHECK
# ==================================================

def check_knowledge_base():

    from src.rag.retriever import search_knowledge

    results = search_knowledge(
        query="Purchase order approval policy",
        top_k=1
    )

    if not results:
        raise ValueError(
            "Knowledge retrieval returned no results."
        )

    return "Knowledge retrieval is available."


# ==================================================
# 6. POLICY DOCUMENT CHECK
# ==================================================

def check_policies():

    required_files = [
        "inventory_policy.txt",
        "procurement_policy.txt",
        "risk_management.txt",
        "supplier_contract.txt"
    ]

    for filename in required_files:

        path = POLICY_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(filename)

        if not path.read_text(
            encoding="utf-8"
        ).strip():
            raise ValueError(
                f"Empty policy: {filename}"
            )

    return "Required policy documents available."


# ==================================================
# 7. SAFE DEPENDENCY CHECK
# ==================================================

def run_check(name, function):

    try:

        message = function()

        return {
            "status": "healthy",
            "message": message
        }

    except Exception:

        logger.exception(
            "Dependency check failed: %s",
            name
        )

        return {
            "status": "unhealthy",
            "message": f"{name} check failed."
        }


# ==================================================
# 8. AGGREGATE READINESS STATUS
# ==================================================

def get_readiness():

    checks = {
        "duckdb": check_database,
        "forecast": check_forecast,
        "mlflow": check_mlflow,
        "ollama": check_ollama,
        "knowledge_base": check_knowledge_base,
        "policies": check_policies
    }

    dependencies = {
        name: run_check(name, function)
        for name, function in checks.items()
    }

    ready = all(
        result["status"] == "healthy"
        for result in dependencies.values()
    )

    return {
        "status": (
            "ready" if ready else "not_ready"
        ),
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "healthy_dependencies": sum(
            result["status"] == "healthy"
            for result in dependencies.values()
        ),
        "total_dependencies": len(dependencies),
        "dependencies": dependencies
    }
