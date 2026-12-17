import hashlib
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

FORECAST_PATH = (
    ROOT / "data/processed/future_forecast.csv"
)

HISTORY_PATH = (
    ROOT / "reports/mlops/forecast_history.jsonl"
)


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def get_forecast_lineage():

    if not FORECAST_PATH.exists():
        raise FileNotFoundError(
            "Published forecast does not exist."
        )

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            "Forecast publication history is missing."
        )

    current_hash = calculate_sha256(
        FORECAST_PATH
    )

    records = []

    for line in HISTORY_PATH.read_text(
        encoding="utf-8"
    ).splitlines():

        if line.strip():
            records.append(json.loads(line))

    published_records = [
        record for record in records
        if record.get("status") == "published"
    ]

    if not published_records:
        raise ValueError(
            "No published forecast audit record found."
        )

    latest = published_records[-1]

    if latest.get("forecast_sha256") != current_hash:

        raise ValueError(
            "Forecast fingerprint does not match "
            "the latest publication audit record."
        )

    return {
        "model_name": latest["model_name"],
        "model_version": latest["model_version"],
        "model_uri": latest["model_uri"],
        "run_id": latest["run_id"],
        "published_at": latest["timestamp"],
        "history_end": latest["history_end"],
        "forecast_sha256": current_hash,
        "lineage_verified": True
    }


if __name__ == "__main__":

    print(json.dumps(
        get_forecast_lineage(),
        indent=2
    ))