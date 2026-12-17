
from fastapi import APIRouter, HTTPException

from src.api.services.monitoring_service import (
    get_monitoring_summary,
    get_drift_report,
    get_performance_report,
    MonitoringServiceError
)


router = APIRouter(
    prefix="/monitoring",
    tags=["Model Monitoring"]
)


def load_report(report_function):

    try:
        return report_function()

    except MonitoringServiceError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read monitoring report."
        ) from error


@router.get("/summary")
def monitoring_summary():
    return load_report(get_monitoring_summary)


@router.get("/drift")
def monitoring_drift():
    return load_report(get_drift_report)


@router.get("/performance")
def monitoring_performance():
    return load_report(get_performance_report)
