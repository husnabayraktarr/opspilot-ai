
import logging

from fastapi import APIRouter, HTTPException

from src.api.services.inventory_service import (
    fetch_inventory_risk,
    fetch_inventory_summary,
    fetch_inventory_recommendations
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/inventory",
    tags=["Inventory Intelligence"]
)


# ==================================================
# 1. INVENTORY RISK
# ==================================================

@router.get(
    "/risk",
    summary="Retrieve inventory risk assessments"
)
def inventory_risk():

    try:

        return fetch_inventory_risk()

    except Exception as error:

        logger.exception(
            "Failed to retrieve inventory risk."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve inventory risk."
        ) from error


# ==================================================
# 2. INVENTORY SUMMARY
# ==================================================

@router.get(
    "/summary",
    summary="Retrieve aggregated inventory metrics"
)
def inventory_summary():

    try:

        return fetch_inventory_summary()

    except Exception as error:

        logger.exception(
            "Failed to retrieve inventory summary."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve inventory summary."
        ) from error


# ==================================================
# 3. REPLENISHMENT RECOMMENDATIONS
# ==================================================

@router.get(
    "/recommendations",
    summary="Retrieve replenishment recommendations"
)
def inventory_recommendations():

    try:

        return fetch_inventory_recommendations()

    except Exception as error:

        logger.exception(
            "Failed to retrieve recommendations."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve recommendations."
        ) from error
