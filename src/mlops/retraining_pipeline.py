
import argparse
import json
import subprocess
import sys
import uuid

from datetime import datetime, timezone
from pathlib import Path

from src.mlops.quality_gates import (
    MODEL_NAME,
    get_client,
    get_alias
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports" / "retraining"

AUDIT_PATH = (
    REPORT_DIR / "pipeline_history.jsonl"
)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path):

    with path.open(encoding="utf-8") as file:

        return json.load(file)


def write_audit(event):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with AUDIT_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                event,
                allow_nan=False
            ) + "\n"
        )


def get_champion_version():

    client = get_client()

    champion = get_alias(
        client,
        "champion"
    )

    if champion is None:

        raise RuntimeError(
            "No champion is available."
        )

    return str(champion.version)


def run_step(name, module):

    print("\n" + "=" * 70, flush=True)

    print(f"STEP: {name}", flush=True)

    print("=" * 70, flush=True)

    started_at = utc_now()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module
        ],
        cwd=ROOT,
        check=False
    )

    step_result = {
        "step": name,
        "module": module,
        "started_at": started_at,
        "finished_at": utc_now(),
        "return_code": result.returncode,
        "status": (
            "PASSED"
            if result.returncode == 0
            else "FAILED"
        )
    }

    return step_result


def execute_pipeline():

    pipeline_id = str(uuid.uuid4())

    champion_before = get_champion_version()

    event = {
        "pipeline_id": pipeline_id,
        "model_name": MODEL_NAME,
        "started_at": utc_now(),
        "champion_before": champion_before,
        "automatic_promotion": False,
        "steps": []
    }

    write_audit({
        **event,
        "status": "STARTED"
    })

    def execute_step(name, module):

        result = run_step(
            name,
            module
        )

        event["steps"].append(result)

        if result["status"] != "PASSED":

            raise RuntimeError(
                f"Pipeline step failed: {name}"
            )

    try:

        # Step 1: Refresh monitoring.

        execute_step(
            "Model Monitoring",
            "src.mlops.monitor_model"
        )

        # Step 2: Evaluate retraining need.

        decision_path = (
            REPORT_DIR
            / "retraining_decision.json"
        )

        decision_path.unlink(
            missing_ok=True
        )

        execute_step(
            "Retraining Decision",
            "src.mlops.retraining_decision"
        )

        decision = read_json(
            decision_path
        )

        event["retraining_decision"] = (
            decision["decision"]
        )

        if str(
            decision["champion_version"]
        ) != champion_before:

            raise RuntimeError(
                "Champion changed during pipeline."
            )

        if not decision["data_quality_passed"]:

            raise RuntimeError(
                "Data quality checks failed."
            )

        if (
            decision["decision"]
            != "RETRAINING_RECOMMENDED"
        ):

            event["status"] = "RETRAINING_SKIPPED"

            event["final_decision"] = (
                decision["decision"]
            )

        else:

            # Step 3: Prepare fresh dataset.

            dataset_path = (
                REPORT_DIR
                / "dataset_report.json"
            )

            dataset_path.unlink(
                missing_ok=True
            )

            execute_step(
                "Dataset Preparation",
                "src.mlops.prepare_retraining_data"
            )

            dataset = read_json(
                dataset_path
            )

            event["dataset_sha256"] = (
                dataset["dataset_sha256"]
            )

            # Step 4: Train and evaluate.

            challenger_path = (
                REPORT_DIR
                / "challenger_report.json"
            )

            challenger_path.unlink(
                missing_ok=True
            )

            execute_step(
                "Challenger Evaluation",
                "src.mlops.train_challengers"
            )

            challenger_report = read_json(
                challenger_path
            )

            if (
                challenger_report["dataset_sha256"]
                != dataset["dataset_sha256"]
            ):

                raise RuntimeError(
                    "Evaluation dataset mismatch."
                )

            if str(
                challenger_report["champion"]
                ["model_version"]
            ) != champion_before:

                raise RuntimeError(
                    "Evaluation champion mismatch."
                )

            if challenger_report[
                "registry_modified"
            ]:

                raise RuntimeError(
                    "Unexpected registry modification."
                )

            event["final_decision"] = (
                challenger_report["decision"]
            )

            event["selected_strategy"] = (
                challenger_report[
                    "selected_strategy"
                ]
            )

            event["mlflow_parent_run_id"] = (
                challenger_report["parent_run_id"]
            )

            event["status"] = "COMPLETED"

    except Exception as error:

        event["status"] = "FAILED"

        event["error"] = str(error)

    # Final registry safety verification.

    try:

        champion_after = get_champion_version()

        event["champion_after"] = (
            champion_after
        )

        event["champion_unchanged"] = (
            champion_before == champion_after
        )

        if not event["champion_unchanged"]:

            event["status"] = "FAILED"

            event["error"] = (
                "Champion changed unexpectedly."
            )

    except Exception as error:

        event["status"] = "FAILED"

        event["registry_verification_error"] = (
            str(error)
        )

    event["finished_at"] = utc_now()

    write_audit(event)

    print("\nRETRAINING PIPELINE SUMMARY")

    print("=" * 70)

    for step in event["steps"]:

        print(
            f"[{step['status']}] "
            f"{step['step']}"
        )

    print("\nPipeline ID:", pipeline_id)

    print("Status:", event["status"])

    print(
        "Final decision:",
        event.get("final_decision")
    )

    print(
        "Selected strategy:",
        event.get("selected_strategy")
    )

    print(
        "Champion before:",
        champion_before
    )

    print(
        "Champion after:",
        event.get("champion_after")
    )

    print(
        "Champion unchanged:",
        event.get("champion_unchanged")
    )

    print("Automatic promotion: False")

    print("Audit history:", AUDIT_PATH)

    if event["status"] == "FAILED":

        print(
            "Error:",
            event.get("error")
        )

        raise SystemExit(1)

    return event


def main():

    parser = argparse.ArgumentParser(
        description=(
            "OpsPilot controlled retraining pipeline"
        )
    )

    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the retraining workflow"
    )

    args = parser.parse_args()

    if not args.run:

        print("\nOPSPILOT RETRAINING PIPELINE")

        print("=" * 65)

        print("Mode: DRY RUN / EXECUTION PLAN")

        print("1. Refresh model monitoring")
        print("2. Evaluate retraining decision")
        print("3. Prepare dataset if authorized")
        print("4. Train and evaluate challengers")
        print("5. Verify champion preservation")
        print("6. Write pipeline audit history")

        print("\nAutomatic promotion: Disabled")

        print("No pipeline steps executed.")

        print(
            "Use --run to execute the workflow."
        )

        return

    execute_pipeline()


if __name__ == "__main__":

    main()
