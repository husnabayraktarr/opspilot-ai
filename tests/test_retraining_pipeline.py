
import json

import pytest

from src.mlops import retraining_pipeline as pipeline


@pytest.fixture
def environment(monkeypatch, tmp_path):

    report_dir = tmp_path / "retraining"

    report_dir.mkdir()

    audit_path = report_dir / "pipeline_history.jsonl"

    monkeypatch.setattr(
        pipeline, "REPORT_DIR", report_dir
    )

    monkeypatch.setattr(
        pipeline, "AUDIT_PATH", audit_path
    )

    monkeypatch.setattr(
        pipeline,
        "get_champion_version",
        lambda: "1"
    )

    state = {
        "decision": "RETRAINING_RECOMMENDED",
        "data_quality_passed": True,
        "dataset_sha256": "test-dataset-hash",
        "evaluation_sha256": "test-dataset-hash",
        "registry_modified": False,
        "fail_module": None,
        "calls": []
    }

    def save_report(filename, content):

        path = report_dir / filename

        path.write_text(
            json.dumps(content),
            encoding="utf-8"
        )

    def fake_run_step(name, module):

        state["calls"].append(module)

        failed = module == state["fail_module"]

        if not failed:

            if module.endswith("retraining_decision"):

                save_report(
                    "retraining_decision.json",
                    {
                        "decision": state["decision"],
                        "champion_version": "1",
                        "data_quality_passed":
                            state["data_quality_passed"]
                    }
                )

            elif module.endswith(
                "prepare_retraining_data"
            ):

                save_report(
                    "dataset_report.json",
                    {
                        "dataset_sha256":
                            state["dataset_sha256"]
                    }
                )

            elif module.endswith("train_challengers"):

                save_report(
                    "challenger_report.json",
                    {
                        "dataset_sha256":
                            state["evaluation_sha256"],
                        "champion": {
                            "model_version": "1"
                        },
                        "registry_modified":
                            state["registry_modified"],
                        "decision": "KEEP_CHAMPION",
                        "selected_strategy": None,
                        "parent_run_id": "test-run-id"
                    }
                )

        return {
            "step": name,
            "module": module,
            "started_at": pipeline.utc_now(),
            "finished_at": pipeline.utc_now(),
            "return_code": 1 if failed else 0,
            "status": "FAILED" if failed else "PASSED"
        }

    monkeypatch.setattr(
        pipeline,
        "run_step",
        fake_run_step
    )

    return state, audit_path


def read_last_event(audit_path):

    lines = audit_path.read_text(
        encoding="utf-8"
    ).splitlines()

    return json.loads(lines[-1])


def test_successful_retraining(environment):

    state, audit_path = environment

    result = pipeline.execute_pipeline()

    assert result["status"] == "COMPLETED"

    assert result["final_decision"] == "KEEP_CHAMPION"

    assert result["champion_unchanged"] is True

    assert result["automatic_promotion"] is False

    assert len(state["calls"]) == 4

    assert read_last_event(audit_path) == result


def test_retraining_skipped(environment):

    state, audit_path = environment

    state["decision"] = "NO_RETRAINING_REQUIRED"

    result = pipeline.execute_pipeline()

    assert result["status"] == "RETRAINING_SKIPPED"

    assert result["champion_unchanged"] is True

    assert len(state["calls"]) == 2

    assert (
        "src.mlops.train_challengers"
        not in state["calls"]
    )


def test_monitoring_failure(environment):

    state, audit_path = environment

    state["fail_module"] = "src.mlops.monitor_model"

    with pytest.raises(SystemExit) as error:

        pipeline.execute_pipeline()

    assert error.value.code == 1

    event = read_last_event(audit_path)

    assert event["status"] == "FAILED"

    assert event["champion_unchanged"] is True

    assert len(state["calls"]) == 1


def test_data_quality_failure(environment):

    state, audit_path = environment

    state["data_quality_passed"] = False

    with pytest.raises(SystemExit):

        pipeline.execute_pipeline()

    event = read_last_event(audit_path)

    assert event["status"] == "FAILED"

    assert "Data quality" in event["error"]

    assert len(state["calls"]) == 2


def test_dataset_fingerprint_mismatch(environment):

    state, audit_path = environment

    state["evaluation_sha256"] = "different-hash"

    with pytest.raises(SystemExit):

        pipeline.execute_pipeline()

    event = read_last_event(audit_path)

    assert event["status"] == "FAILED"

    assert "dataset mismatch" in event["error"]

    assert event["champion_unchanged"] is True


def test_unexpected_registry_modification(environment):

    state, audit_path = environment

    state["registry_modified"] = True

    with pytest.raises(SystemExit):

        pipeline.execute_pipeline()

    event = read_last_event(audit_path)

    assert event["status"] == "FAILED"

    assert "registry modification" in event["error"]


def test_champion_changes(environment, monkeypatch):

    state, audit_path = environment

    versions = iter(["1", "2"])

    monkeypatch.setattr(
        pipeline,
        "get_champion_version",
        lambda: next(versions)
    )

    with pytest.raises(SystemExit):

        pipeline.execute_pipeline()

    event = read_last_event(audit_path)

    assert event["status"] == "FAILED"

    assert event["champion_before"] == "1"

    assert event["champion_after"] == "2"

    assert event["champion_unchanged"] is False
