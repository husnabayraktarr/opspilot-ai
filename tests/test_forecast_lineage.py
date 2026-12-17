import json

import pytest

from src.ai import forecast_lineage


@pytest.fixture
def published_forecast(
    tmp_path,
    monkeypatch
):

    forecast = tmp_path / "forecast.csv"

    forecast.write_text(
        "order_date,predicted_demand\n"
        "2018-08-01,20\n",
        encoding="utf-8"
    )

    history = tmp_path / "history.jsonl"

    fingerprint = (
        forecast_lineage.calculate_sha256(
            forecast
        )
    )

    record = {
        "model_name": "Test-Forecast",
        "model_version": "1",
        "model_uri": "models:/Test-Forecast/1",
        "run_id": "test-run",
        "timestamp": "2026-12-17T00:00:00Z",
        "history_end": "2018-07-31",
        "forecast_sha256": fingerprint,
        "status": "published"
    }

    history.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        forecast_lineage,
        "FORECAST_PATH",
        forecast
    )

    monkeypatch.setattr(
        forecast_lineage,
        "HISTORY_PATH",
        history
    )

    return forecast, history


def test_valid_forecast_lineage(
    published_forecast
):

    result = (
        forecast_lineage.get_forecast_lineage()
    )

    assert result["lineage_verified"] is True
    assert result["model_version"] == "1"


def test_modified_forecast_rejected(
    published_forecast
):

    forecast, _ = published_forecast

    forecast.write_text(
        "order_date,predicted_demand\n"
        "2018-08-01,999\n",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="fingerprint"
    ):

        forecast_lineage.get_forecast_lineage()


def test_missing_forecast_rejected(
    published_forecast
):

    forecast, _ = published_forecast

    forecast.unlink()

    with pytest.raises(FileNotFoundError):

        forecast_lineage.get_forecast_lineage()


def test_missing_audit_history_rejected(
    published_forecast
):

    _, history = published_forecast

    history.unlink()

    with pytest.raises(FileNotFoundError):

        forecast_lineage.get_forecast_lineage()


def test_unpublished_forecast_rejected(
    published_forecast
):

    _, history = published_forecast

    record = json.loads(
        history.read_text(
            encoding="utf-8"
        )
    )

    record["status"] = "staged"

    history.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="No published"
    ):

        forecast_lineage.get_forecast_lineage()