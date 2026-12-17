
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.mlops.quality_gates import (
    MODEL_NAME,
    get_client,
    get_alias,
    evaluate_candidate,
    print_checks
)


ROOT_DIR = Path(__file__).resolve().parents[2]

AUDIT_PATH = (
    ROOT_DIR
    / "reports"
    / "mlops"
    / "deployment_history.jsonl"
)


def write_audit(event):

    AUDIT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    event["timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    with AUDIT_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(event) + "\n"
        )


def promote_model(apply=False):

    client = get_client()

    candidate = get_alias(client, "candidate")

    if candidate is None:
        raise RuntimeError("No candidate model found.")

    champion = get_alias(client, "champion")

    candidate_version = str(candidate.version)

    previous_version = (
        str(champion.version)
        if champion is not None
        else None
    )

    print("\nMODEL PROMOTION")
    print(f"Candidate: {candidate_version}")
    print(f"Current champion: {previous_version}")

    # Run quality gates again before promotion
    checks = evaluate_candidate(
        client,
        candidate
    )

    passed = print_checks(checks)

    event = {
        "action": "promotion",
        "model_name": MODEL_NAME,
        "candidate_version": candidate_version,
        "previous_champion": previous_version,
        "checks": checks
    }

    if not passed:

        event["status"] = "rejected"

        write_audit(event)

        raise SystemExit(
            "Promotion rejected: quality gates failed."
        )

    if previous_version == candidate_version:

        print("\nCandidate is already the champion.")

        return

    if not apply:

        print("\nDRY RUN SUCCESSFUL")
        print("No registry aliases were changed.")
        print("Use --apply to approve promotion.")

        return

    # Preserve the existing champion
    if champion is not None:

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="previous_champion",
            version=previous_version
        )

    # Record the planned change before updating aliases
    event["status"] = "started"
    write_audit(event)

    # Promote the candidate
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=candidate_version
    )

    event["status"] = "successful"
    event["new_champion"] = candidate_version

    write_audit(event)

    print("\nMODEL PROMOTION SUCCESSFUL")
    print("-" * 60)
    print(f"Champion version: {candidate_version}")
    print(f"Previous champion: {previous_version}")

    print(
        f"Model URI: models:/{MODEL_NAME}@champion"
    )

    print(f"Audit history: {AUDIT_PATH}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the approved alias change."
    )

    args = parser.parse_args()

    promote_model(apply=args.apply)
