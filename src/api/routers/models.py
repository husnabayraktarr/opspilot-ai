
import logging

from fastapi import APIRouter, HTTPException
from mlflow.exceptions import MlflowException

from src.api.services.model_service import (
    fetch_champion_model,
    fetch_model_versions
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/models",
    tags=["Model Registry"]
)


def execute_model_service(service):

    try:

        return service()

    except (MlflowException, ValueError) as error:

        logger.exception(
            "Model registry request failed."
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Required model registry "
                "information is unavailable."
            )
        ) from error

    except Exception as error:

        logger.exception(
            "Model metadata processing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve model metadata."
        ) from error


@router.get(
    "/champion",
    summary="Retrieve active champion model"
)
def champion_model():

    return execute_model_service(
        fetch_champion_model
    )


@router.get(
    "/versions",
    summary="Retrieve registered model versions"
)
def model_versions():

    return execute_model_service(
        fetch_model_versions
    )
