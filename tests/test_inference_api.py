from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.api.main import app

from src.api.routers import prediction as router_module

from src.api.services import inference_service as service

from src.api.schemas.prediction import PredictionRequest


client = TestClient(app)

ROOT = Path(__file__).resolve().parents[1]

FORECAST_PATH = (
    ROOT / "data" / "processed" / "future_forecast.csv"
)


# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture
def fake_registry(monkeypatch):
    version = SimpleNamespace(
        version="1", status="READY", run_id="test-run-1"
    )
    registry = Mock()
    registry.get_model_version_by_alias.return_value = version

    model = Mock()
    model.predict.return_value = np.array([20.0])
    loader = Mock(return_value=model)

    # Replace the module dependency, not attributes on real MLflow.
    fake_mlflow = SimpleNamespace(
        set_tracking_uri=Mock(),
        pyfunc=SimpleNamespace(load_model=loader),
    )
    monkeypatch.setattr(service, "mlflow", fake_mlflow)
    monkeypatch.setattr(service, "MlflowClient", Mock(return_value=registry))

    # Both direct cache tests and API requests use this isolated cache.
    cache = service.ChampionModelCache()
    monkeypatch.setattr(service, "MODEL_CACHE", cache)

    return registry, loader, model, cache


@pytest.fixture
def fake_history(monkeypatch):

    history = pd.Series(
        [20.0] * 60,
        index=pd.date_range(
            end="2018-07-31",
            periods=60,
            freq="D"
        ),
        name="demand"
    )

    history.index.name = "order_date"

    monkeypatch.setattr(
        service,
        "load_history",
        lambda: history.copy()
    )

    return history


# ==========================================================
# SECTION 1 — REQUEST VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "payload",
    [
        {"horizon": 0},
        {"horizon": -5},
        {"horizon": 31},
        {"horizon": 365},
        {"horizon": 7.5},
        {"horizon": "7"},
        {"horizon": True},
        {"horizon": None},
        {"category": "electronics"},
        {"category": "unknown"},
        {"horizon": 7, "unexpected": "value"}
    ]
)
def test_invalid_prediction_requests(
    payload,
    monkeypatch
):

    generate = Mock()

    monkeypatch.setattr(
        router_module,
        "generate_prediction",
        generate
    )

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    generate.assert_not_called()


# ==========================================================
# SECTION 2 — MODEL CACHE
# ==========================================================

def test_model_cache_reuses_champion(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    model_1, metadata_1 = cache.get_model()

    model_2, metadata_2 = cache.get_model()

    assert model_1 is model_2

    assert metadata_1 == metadata_2

    assert metadata_1["model_version"] == "1"

    assert loader.call_count == 1

    assert (
        registry.get_model_version_by_alias.call_count
        == 2
    )


def test_cache_refreshes_after_promotion(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    old_model, old_metadata = cache.get_model()

    registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="2",
            status="READY",
            run_id="test-run-2"
        )
    )

    new_model = Mock()

    loader.return_value = new_model

    loaded_model, metadata = cache.get_model()

    assert old_metadata["model_version"] == "1"

    assert metadata["model_version"] == "2"

    assert metadata["run_id"] == "test-run-2"

    assert loaded_model is new_model

    assert loaded_model is not old_model

    assert loader.call_count == 2

    assert metadata["model_uri"].endswith("/2")


def test_cache_refreshes_after_rollback(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    cache.get_model()

    registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="2",
            status="READY",
            run_id="test-run-2"
        )
    )

    cache.get_model()

    registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="1",
            status="READY",
            run_id="test-run-1"
        )
    )

    _, metadata = cache.get_model()

    assert metadata["model_version"] == "1"

    assert loader.call_count == 3


def test_unready_champion_rejected(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="2",
            status="PENDING_REGISTRATION",
            run_id="test-run-2"
        )
    )

    with pytest.raises(
        service.ModelUnavailableError
    ):

        cache.get_model()

    loader.assert_not_called()


def test_registry_connection_failure(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    registry.get_model_version_by_alias.side_effect = (
        ConnectionError("MLflow unavailable")
    )

    with pytest.raises(
        service.ModelUnavailableError
    ):

        cache.get_model()


def test_model_loading_failure(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    loader.side_effect = RuntimeError(
        "Model artifact unavailable"
    )

    with pytest.raises(
        service.ModelUnavailableError
    ):

        cache.get_model()


def test_failed_refresh_preserves_cache(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    old_model, old_metadata = cache.get_model()

    registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="2",
            status="READY",
            run_id="test-run-2"
        )
    )

    loader.side_effect = RuntimeError(
        "New model unavailable"
    )

    with pytest.raises(
        service.ModelUnavailableError
    ):

        cache.get_model()

    assert cache._model is old_model

    assert cache._metadata == old_metadata


def test_cache_clear(
    fake_registry
):

    registry, loader, model, cache = fake_registry

    cache.get_model()

    cache.clear()

    cache.get_model()

    assert loader.call_count == 2


# ==========================================================
# SECTION 3 — PREDICTION EXECUTION
# ==========================================================

@pytest.mark.parametrize(
    "horizon",
    [1, 7, 14, 30]
)
def test_valid_prediction_horizons(
    horizon,
    fake_registry,
    fake_history
):

    response = client.post(
        "/predict",
        json={
            "category": "health_beauty",
            "horizon": horizon
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["forecast_days"] == horizon

    assert len(result["predictions"]) == horizon

    assert result["model_version"] == "1"

    assert result["published"] is False

    assert result["total_predicted_demand"] == (
        20.0 * horizon
    )

    assert result["average_daily_demand"] == 20.0

    assert result["history_end"] == "2018-07-31"

    assert result["forecast_start"] == "2018-08-01"

    assert result["data_type"] == "historical_simulation"


def test_prediction_dates_are_continuous(
    fake_registry,
    fake_history
):

    response = client.post(
        "/predict",
        json={"horizon": 7}
    )

    assert response.status_code == 200

    dates = pd.to_datetime([
        item["date"]
        for item in response.json()["predictions"]
    ])

    expected = pd.date_range(
        "2018-08-01",
        periods=7,
        freq="D"
    )

    assert dates.equals(expected)


def test_request_ids_are_unique(
    fake_registry,
    fake_history
):

    first = client.post(
        "/predict",
        json={"horizon": 1}
    )

    second = client.post(
        "/predict",
        json={"horizon": 1}
    )

    assert first.status_code == 200

    assert second.status_code == 200

    assert (
        first.json()["request_id"]
        != second.json()["request_id"]
    )


def test_prediction_does_not_mutate_history(
    fake_registry,
    fake_history
):

    original = fake_history.copy()

    service.recursive_forecast(
        model=fake_registry[2],
        history=fake_history,
        horizon=7
    )

    pd.testing.assert_series_equal(
        fake_history,
        original
    )


def test_negative_prediction_is_clipped(
    fake_registry,
    fake_history
):

    registry, loader, model, cache = fake_registry

    model.predict.return_value = np.array([-5.0])

    response = client.post(
        "/predict",
        json={"horizon": 3}
    )

    assert response.status_code == 200

    assert response.json()[
        "total_predicted_demand"
    ] == 0.0

    assert all(
        item["predicted_demand"] == 0.0
        for item in response.json()["predictions"]
    )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_nonfinite_predictions_rejected(
    invalid_value,
    fake_registry,
    fake_history
):

    registry, loader, model, cache = fake_registry

    model.predict.return_value = np.array([
        invalid_value
    ])

    response = client.post(
        "/predict",
        json={"horizon": 1}
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Forecast generation failed."
    )


# ==========================================================
# SECTION 4 — API FAILURE HANDLING
# ==========================================================

def test_model_unavailable_returns_503(
    monkeypatch
):

    monkeypatch.setattr(
        router_module,
        "generate_prediction",
        Mock(
            side_effect=service.ModelUnavailableError(
                "Champion model is unavailable."
            )
        )
    )

    response = client.post(
        "/predict",
        json={"horizon": 7}
    )

    assert response.status_code == 503


def test_inference_failure_returns_500(
    monkeypatch
):

    monkeypatch.setattr(
        router_module,
        "generate_prediction",
        Mock(
            side_effect=service.InferenceError(
                "Forecast generation failed."
            )
        )
    )

    response = client.post(
        "/predict",
        json={"horizon": 7}
    )

    assert response.status_code == 500


def test_missing_history_returns_500(
    fake_registry,
    monkeypatch
):

    monkeypatch.setattr(
        service,
        "load_history",
        Mock(
            side_effect=FileNotFoundError(
                "Historical data unavailable"
            )
        )
    )

    response = client.post(
        "/predict",
        json={"horizon": 7}
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Forecast generation failed."
    )


# ==========================================================
# SECTION 5 — REAL INTEGRATION TESTS
# Requires running MLflow and published forecast artifacts.
# ==========================================================

def test_batch_online_forecast_consistency():

    published_response = client.get(
        "/forecast/daily"
    )

    online_response = client.post(
        "/predict",
        json={
            "category": "health_beauty",
            "horizon": 30
        }
    )

    assert published_response.status_code == 200

    assert online_response.status_code == 200

    published = published_response.json()

    online = online_response.json()

    assert published["lineage_verified"] is True

    assert published["model_version"] == (
        online["model_version"]
    )

    assert published["category"] == online["category"]

    assert len(published["predictions"]) == 30

    assert len(online["predictions"]) == 30

    for batch, prediction in zip(
        published["predictions"],
        online["predictions"]
    ):

        assert batch["date"] == prediction["date"]

        assert batch["predicted_demand"] == (
            pytest.approx(
                prediction["predicted_demand"],
                abs=0.01
            )
        )


def test_online_prediction_does_not_publish():

    assert FORECAST_PATH.exists()

    before = hashlib.sha256(
        FORECAST_PATH.read_bytes()
    ).hexdigest()

    response = client.post(
        "/predict",
        json={"horizon": 7}
    )

    assert response.status_code == 200

    assert response.json()["published"] is False

    after = hashlib.sha256(
        FORECAST_PATH.read_bytes()
    ).hexdigest()

    assert before == after


def test_real_model_lineage():

    champion_response = client.get(
        "/models/champion"
    )

    prediction_response = client.post(
        "/predict",
        json={"horizon": 1}
    )

    assert champion_response.status_code == 200

    assert prediction_response.status_code == 200

    champion = champion_response.json()

    prediction = prediction_response.json()

    assert champion["model_name"] == (
        prediction["model_name"]
    )

    assert champion["model_version"] == (
        prediction["model_version"]
    )

    assert champion["run_id"] == (
        prediction["run_id"]
    )

    assert champion["model_uri"] == (
        prediction["model_uri"]
    )
