
import pytest

from unittest.mock import patch
from fastapi.testclient import TestClient

from src.api.main import app

from src.api.services.monitoring_service import (
    MonitoringServiceError
)

from src.api.services.retraining_service import (
    RetrainingServiceError
)


client = TestClient(app)

ENDPOINTS = [
    "/monitoring/summary",
    "/monitoring/drift",
    "/monitoring/performance",
    "/retraining/status"
]


# 1. Real endpoint integration

@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_endpoint_success(endpoint):

    response = client.get(endpoint)

    assert response.status_code == 200
    assert isinstance(response.json(), dict)
    assert response.json()


# 2. Drift report structure

def test_drift_report_structure():

    response = client.get("/monitoring/drift")

    data = response.json()

    assert response.status_code == 200
    assert isinstance(data["feature_drift"], list)
    assert isinstance(data["prediction_drift"], list)
    assert len(data["feature_drift"]) > 0
    assert len(data["prediction_drift"]) > 0


# 3. Performance report structure

def test_performance_report_structure():

    response = client.get("/monitoring/performance")

    assert response.status_code == 200
    assert isinstance(response.json()["performance"], list)
    assert len(response.json()["performance"]) > 0


# 4. Retraining report structure

def test_retraining_report_structure():

    response = client.get("/retraining/status")

    data = response.json()

    assert response.status_code == 200
    assert "retraining_decision" in data
    assert "challenger_evaluation" in data
    assert "latest_pipeline_run" in data
    assert data["read_only"] is True


# 5. Missing monitoring reports

@pytest.mark.parametrize("endpoint,function", [
    ("/monitoring/summary", "get_monitoring_summary"),
    ("/monitoring/drift", "get_drift_report"),
    ("/monitoring/performance", "get_performance_report")
])
def test_missing_monitoring_report(endpoint, function):

    target = f"src.api.routers.monitoring.{function}"

    with patch(
        target,
        side_effect=MonitoringServiceError("Report unavailable")
    ):

        response = client.get(endpoint)

    assert response.status_code == 503


# 6. Missing retraining report

def test_missing_retraining_report():

    with patch(
        "src.api.routers.retraining.get_retraining_status",
        side_effect=RetrainingServiceError("Report unavailable")
    ):

        response = client.get("/retraining/status")

    assert response.status_code == 503


# 7. Unexpected monitoring failure

def test_monitoring_internal_error():

    with patch(
        "src.api.routers.monitoring.get_monitoring_summary",
        side_effect=RuntimeError("Internal failure")
    ):

        response = client.get("/monitoring/summary")

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to read monitoring report."
    )


# 8. Unexpected retraining failure

def test_retraining_internal_error():

    with patch(
        "src.api.routers.retraining.get_retraining_status",
        side_effect=RuntimeError("Internal failure")
    ):

        response = client.get("/retraining/status")

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to read retraining report."
    )


# 9. Read-only HTTP methods

@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_post_not_allowed(endpoint):

    response = client.post(endpoint)

    assert response.status_code == 405
