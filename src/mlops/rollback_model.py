import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.mlops.quality_gates import (
    MODEL_NAME,
    get_client,
    get_alias,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUDIT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "mlops"
    / "deployment_history.jsonl"
)


def write_audit(event):
    """Append a rollback event to the audit history."""

    AUDIT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    event = {
        **event,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with AUDIT_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:
        file.write(json.dumps(event) + "\n")


def rollback_model(apply=False, reason=None):
    """Restore the previous approved champion."""

    client = get_client()

    champion = get_alias(
        client,
        "champion"
    )

    previous = get_alias(
        client,
        "previous_champion"
    )

    print("\nMODEL ROLLBACK")
    print("=" * 60)

    if champion is None:
        print("ROLLBACK BLOCKED")
        print("No champion model is assigned.")
        return False

    print(
        f"Current champion: Version "
        f"{champion.version}"
    )

    if previous is None:
        print("Previous champion: None")
        print("\nROLLBACK BLOCKED")
        print(
            "No previous champion is available."
        )
        print(
            "The current champion remains unchanged."
        )
        return False

    print(
        f"Rollback target: Version "
        f"{previous.version}"
    )

    if champion.version == previous.version:
        print("\nROLLBACK BLOCKED")
        print(
            "Champion and previous champion "
            "refer to the same version."
        )
        return False

    if str(previous.status) != "READY":
        print("\nROLLBACK BLOCKED")
        print("Previous model is not READY.")
        return False

    previous_run = client.get_run(
        previous.run_id
    )

    if previous_run.info.status != "FINISHED":
        print("\nROLLBACK BLOCKED")
        print(
            "Previous model training run "
            "is not FINISHED."
        )
        return False

    if not apply:
        print("\nDRY RUN SUCCESSFUL")
        print("No registry aliases were changed.")
        print(
            "Use --apply --reason "
            "'Your rollback reason' to proceed."
        )
        return True

    if not reason or not reason.strip():
        print("\nROLLBACK BLOCKED")
        print("A rollback reason is required.")
        return False

    event = {
        "action": "rollback",
        "model_name": MODEL_NAME,
        "old_champion": str(champion.version),
        "rollback_target": str(previous.version),
        "reason": reason.strip()
    }

    write_audit({
        **event,
        "status": "started"
    })

    try:
        # Check that the champion has not changed
        # since the rollback was evaluated.
        current = get_alias(client, "champion")
        target = get_alias(
            client, "previous_champion"
        )

        if (
            current is None
            or current.version != champion.version
            or target is None
            or target.version != previous.version
        ):
            raise RuntimeError(
                "Registry changed during rollback."
            )

        # Restore the previous champion.
        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            previous.version
        )

        # Identify the model removed from service.
        client.set_registered_model_alias(
            MODEL_NAME,
            "rolled_back",
            champion.version
        )

        # Avoid pointing previous_champion
        # at the newly restored champion.
        client.delete_registered_model_alias(
            MODEL_NAME,
            "previous_champion"
        )

        restored = get_alias(
            client,
            "champion"
        )

        if (
            restored is None
            or restored.version != previous.version
        ):
            raise RuntimeError(
                "Champion verification failed."
            )

        write_audit({
            **event,
            "status": "successful",
            "new_champion": str(restored.version)
        })

        print("\nROLLBACK SUCCESSFUL")
        print("-" * 60)
        print(
            f"Restored champion: "
            f"Version {restored.version}"
        )
        print(
            f"Rolled-back model: "
            f"Version {champion.version}"
        )
        print(f"Audit history: {AUDIT_PATH}")

        return True

    except Exception as error:

        write_audit({
            **event,
            "status": "failed",
            "error": str(error)
        })

        print("\nROLLBACK FAILED")
        print(str(error))
        print(
            "Inspect the registry immediately. "
            "Some alias changes may have occurred."
        )

        raise


def main():

    parser = argparse.ArgumentParser(
        description="OpsPilot model rollback"
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the rollback"
    )

    parser.add_argument(
        "--reason",
        type=str,
        default=None,
        help="Reason for rollback"
    )

    args = parser.parse_args()

    success = rollback_model(
        apply=args.apply,
        reason=args.reason
    )

    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()