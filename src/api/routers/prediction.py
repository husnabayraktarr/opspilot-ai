from fastapi import APIRouter, HTTPException

from src.api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from src.api.services.inference_service import (
    generate_prediction,
    ModelUnavailableError,
    InferenceError
)


router = APIRouter(
    tags=["Model Inference"]
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Generate an on-demand demand forecast",
    description=(
        "Generate predictions using the current "
        "MLflow champion model and historical "
        "demand data. Predictions are not published "
        "or used to execute purchases."
    ),
    responses={
        422: {
            "description": "Invalid prediction request"
        },
        503: {
            "description": "Champion model unavailable"
        },
        500: {
            "description": "Inference failure"
        }
    }
)
def predict(request: PredictionRequest):

    try:

        return generate_prediction(request)

    except ModelUnavailableError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except InferenceError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error