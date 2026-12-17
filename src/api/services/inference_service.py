import logging
import threading
import time
from uuid import uuid4

import mlflow
import numpy as np

from mlflow import MlflowClient

from src.mlops.config import (
    MODEL_NAME,
    TRACKING_URI
)

from src.mlops.registry_inference import (
    CATEGORY,
    load_history,
    recursive_forecast
)

from src.api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
    DailyPrediction
)


logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class InferenceError(RuntimeError):
    pass


class ChampionModelCache:

    def __init__(self):

        self._lock = threading.Lock()

        self._model = None

        self._metadata = None

    def get_model(self):

        with self._lock:

            try:

                mlflow.set_tracking_uri(
                    TRACKING_URI
                )

                client = MlflowClient(
                    tracking_uri=TRACKING_URI
                )

                version = (
                    client.get_model_version_by_alias(
                        MODEL_NAME,
                        "champion"
                    )
                )

                if version.status != "READY":

                    raise ModelUnavailableError(
                        "Champion model is not READY."
                    )

                version_number = str(
                    version.version
                )

                model_uri = (
                    f"models:/{MODEL_NAME}/"
                    f"{version_number}"
                )

                metadata = {
                    "model_name": MODEL_NAME,
                    "model_version": version_number,
                    "model_uri": model_uri,
                    "run_id": version.run_id
                }

                # Reuse the cached model only when
                # the champion version is unchanged.

                if (
                    self._model is not None
                    and self._metadata == metadata
                ):

                    logger.info(
                        "Using cached champion version %s",
                        version_number
                    )

                    return (
                        self._model,
                        self._metadata.copy()
                    )

                logger.info(
                    "Loading champion version %s",
                    version_number
                )

                new_model = mlflow.pyfunc.load_model(
                    model_uri
                )

                # Update the cache only after a
                # successful model load.

                self._model = new_model

                self._metadata = metadata

                return (
                    self._model,
                    self._metadata.copy()
                )

            except ModelUnavailableError:
                raise

            except Exception as error:

                logger.exception(
                    "Champion model loading failed."
                )

                raise ModelUnavailableError(
                    "Champion model is unavailable."
                ) from error

    def clear(self):

        with self._lock:

            self._model = None

            self._metadata = None


MODEL_CACHE = ChampionModelCache()

PREDICTION_LOCK = threading.Lock()


def generate_prediction(
    request: PredictionRequest
) -> PredictionResponse:

    start_time = time.perf_counter()

    request_id = str(uuid4())

    if request.category != CATEGORY:

        raise ValueError(
            "Unsupported forecast category."
        )

    model, metadata = MODEL_CACHE.get_model()

    try:

        history = load_history()

        if history.empty:

            raise ValueError(
                "Historical demand is unavailable."
            )

        if (history < 0).any():

            raise ValueError(
                "Negative historical demand detected."
            )

        # Serialize model execution within this
        # process to avoid concurrent model access.

        with PREDICTION_LOCK:

            forecast = recursive_forecast(
                model=model,
                history=history,
                horizon=request.horizon
            )

        if len(forecast) != request.horizon:

            raise ValueError(
                "Unexpected prediction count."
            )

        values = forecast[
            "predicted_demand"
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                "Non-finite predictions detected."
            )

        if (values < 0).any():

            raise ValueError(
                "Negative predictions detected."
            )

        predictions = [

            DailyPrediction(
                date=row.order_date.date(),
                predicted_demand=round(
                    float(row.predicted_demand),
                    2
                )
            )

            for row in forecast.itertuples(
                index=False
            )
        ]

        elapsed = time.perf_counter() - start_time

        logger.info(
            "Prediction completed: request=%s "
            "version=%s horizon=%s latency=%.4f",
            request_id,
            metadata["model_version"],
            request.horizon,
            elapsed
        )

        return PredictionResponse(

            request_id=request_id,

            data_type="historical_simulation",

            demand_definition=(
                "Historical delivered sales proxy"
            ),

            category=request.category,

            model_name=metadata["model_name"],

            model_version=metadata["model_version"],

            model_uri=metadata["model_uri"],

            run_id=metadata["run_id"],

            history_end=history.index[-1].date(),

            forecast_start=predictions[0].date,

            forecast_end=predictions[-1].date,

            forecast_days=len(predictions),

            total_predicted_demand=round(
                float(values.sum()),
                2
            ),

            average_daily_demand=round(
                float(values.mean()),
                2
            ),

            inference_time_seconds=round(
                elapsed,
                4
            ),

            published=False,

            predictions=predictions
        )

    except Exception as error:

        logger.exception(
            "Prediction failed: request=%s",
            request_id
        )

        raise InferenceError(
            "Forecast generation failed."
        ) from error