
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.api.health import get_readiness

from src.api.routers.sales import (
    router as sales_router
)

from src.api.routers.inventory import (
    router as inventory_router
)

from src.api.routers.forecast import (
    router as forecast_router
)

from src.api.routers.models import (
    router as models_router
)
from src.api.routers.prediction import (
    router as prediction_router
)

from src.api.routers.assistant import router as assistant_router

from src.api.routers.monitoring import router as monitoring_router
from src.api.routers.retraining import router as retraining_router

# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

APP_NAME = "OpsPilot AI"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = """
OpsPilot AI is an intelligent supply chain
operations platform integrating:

- Data Engineering
- Business Analytics
- Demand Forecasting
- Inventory Intelligence
- Machine Learning Operations
- Retrieval-Augmented Generation
- Deterministic Business Reasoning

This application uses historical business data
and synthetic inventory and company policies
for demonstration purposes.
"""


# ==================================================
# 2. INITIALIZE FASTAPI
# ==================================================

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ==================================================
# 3. REGISTER ROUTERS
# ==================================================

app.include_router(sales_router)
app.include_router(inventory_router)
app.include_router(forecast_router)
app.include_router(models_router)
app.include_router(prediction_router)
app.include_router(assistant_router)

app.include_router(monitoring_router)
app.include_router(retraining_router)

# ==================================================
# 4. ROOT ENDPOINT
# ==================================================

@app.get(
    "/",
    tags=["System"],
    summary="Application information"
)
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "description": (
            "Intelligent Supply Chain "
            "Operations Platform"
        ),
        "documentation": "/docs",
        "health_check": "/health",
        "readiness_check": "/ready",
        "business_endpoints": {
            "sales_metrics": "/sales/metrics",
            "top_categories": "/sales/categories",
            "inventory_risk": "/inventory/risk",
            "inventory_summary": "/inventory/summary",
            "inventory_recommendations": (
                "/inventory/recommendations"
            ),
            "forecast_summary": "/forecast/summary",
            "daily_forecast": "/forecast/daily",
            "forecast_lineage": "/forecast/lineage",
            "champion_model": "/models/champion",
            "model_versions": "/models/versions"
        }
    }


# ==================================================
# 5. LIVENESS ENDPOINT
# ==================================================

@app.get(
    "/health",
    tags=["System"],
    summary="Application liveness check"
)
def health_check():

    return {
        "status": "healthy",
        "application": APP_NAME,
        "version": APP_VERSION,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ==================================================
# 6. READINESS ENDPOINT
# ==================================================

@app.get(
    "/ready",
    tags=["System"],
    summary="Application dependency readiness",
    responses={
        503: {
            "description": "Dependency unavailable"
        }
    }
)
def readiness_check():

    result = get_readiness()

    status_code = (
        200
        if result["status"] == "ready"
        else 503
    )

    return JSONResponse(
        status_code=status_code,
        content=result
    )
