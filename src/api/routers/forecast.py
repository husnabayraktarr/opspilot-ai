
import logging

from fastapi import APIRouter, HTTPException

from src.api.services.forecast_service import (
    fetch_forecast_summary,
    fetch_daily_forecast,
    fetch_forecast_lineage
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/forecast",
    tags=["Demand Forecasting"]
)


def execute_forecast_service(service):

    try:

        return service()

    except (FileNotFoundError, ValueError) as error:

        logger.exception(
            "Forecast validation failed."
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "A verified published forecast "
                "is unavailable."
            )
        ) from error

    except Exception as error:

        logger.exception(
            "Forecast processing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Forecast processing failed."
        ) from error


@router.get(
    "/summary",
    summary="Retrieve published forecast summary"
)
def forecast_summary():

    return execute_forecast_service(
        fetch_forecast_summary
    )


@router.get(
    "/daily",
    summary="Retrieve daily demand predictions"
)
def daily_forecast():

    return execute_forecast_service(
        fetch_daily_forecast
    )


@router.get(
    "/lineage",
    summary="Verify published forecast lineage"
)
def forecast_lineage():

    return execute_forecast_service(
        fetch_forecast_lineage
    )
