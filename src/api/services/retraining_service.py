
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RETRAINING_DIR = PROJECT_ROOT / "reports" / "retraining"


class RetrainingServiceError(Exception):
    pass


def read_json_report(filename):

    path = RETRAINING_DIR / filename

    if not path.is_file():
        raise RetrainingServiceError(
            f"Retraining report unavailable: {filename}"
        )

    return json.loads(path.read_text(encoding="utf-8"))


def get_latest_pipeline_run():

    path = RETRAINING_DIR / "pipeline_history.jsonl"

    if not path.is_file():
        return None

    lines = [
        line for line in
        path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    return json.loads(lines[-1]) if lines else None


def get_retraining_status():

    return {
        "retraining_decision": read_json_report(
            "retraining_decision.json"
        ),
        "challenger_evaluation": read_json_report(
            "challenger_report.json"
        ),
        "latest_pipeline_run": get_latest_pipeline_run(),
        "read_only": True
    }
