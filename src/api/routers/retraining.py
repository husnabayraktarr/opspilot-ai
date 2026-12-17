
from fastapi import APIRouter, HTTPException

from src.api.services.retraining_service import (
    get_retraining_status,
    RetrainingServiceError
)


router = APIRouter(
    prefix="/retraining",
    tags=["Model Retraining"]
)


@router.get("/status")
def retraining_status():

    try:
        return get_retraining_status()

    except RetrainingServiceError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read retraining report."
        ) from error
