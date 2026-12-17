
import logging

from fastapi import APIRouter, HTTPException

from src.api.services.sales_service import (
    fetch_sales_metrics,
    fetch_top_categories
)


logger = logging.getLogger(__name__)


# ==================================================
# 1. ROUTER CONFIGURATION
# ==================================================

router = APIRouter(
    prefix="/sales",
    tags=["Business Analytics"]
)


# ==================================================
# 2. SALES METRICS ENDPOINT
# ==================================================

@router.get(
    "/metrics",
    summary="Retrieve historical sales metrics",
    responses={
        500: {
            "description": "Internal processing error"
        }
    }
)
def sales_metrics():

    try:

        return fetch_sales_metrics()

    except Exception as error:

        logger.exception(
            "Failed to retrieve sales metrics."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve sales metrics."
        ) from error


# ==================================================
# 3. TOP CATEGORIES ENDPOINT
# ==================================================

@router.get(
    "/categories",
    summary="Retrieve top five product categories",
    responses={
        500: {
            "description": "Internal processing error"
        }
    }
)
def sales_categories():

    try:

        return fetch_top_categories()

    except Exception as error:

        logger.exception(
            "Failed to retrieve category metrics."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve category metrics."
        ) from error
