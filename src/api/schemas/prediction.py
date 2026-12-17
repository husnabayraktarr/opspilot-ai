from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: Literal["health_beauty"] = "health_beauty"

    horizon: int = Field(
        default=30,
        ge=1,
        le=30,
        strict=True,
        description="Number of days to forecast"
    )


class DailyPrediction(BaseModel):

    date: date

    predicted_demand: float = Field(
        ge=0,
        allow_inf_nan=False
    )


class PredictionResponse(BaseModel):

    request_id: str

    data_type: Literal["historical_simulation"]

    demand_definition: str

    category: str

    model_name: str

    model_version: str

    model_uri: str

    run_id: str

    history_end: date

    forecast_start: date

    forecast_end: date

    forecast_days: int

    total_predicted_demand: float

    average_daily_demand: float

    inference_time_seconds: float

    published: bool

    predictions: list[DailyPrediction]