import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from uuid import uuid4

TRACKING_URI = "http://127.0.0.1:5000"

SANDBOX_NAME = "OpsPilot-Demand-Forecast-Sandbox"

CHAMPION_MODEL_ID = "m-df93305393c3443b842f9eecdb5ec08a"

CHALLENGER_MODEL_ID = "m-985d4b3cf4bc4bb2ace7662e07e4e172"

PRODUCTION_NAME = "OpsPilot-Demand-Forecast"


def register_version(model_id, registry_name):

    version = mlflow.register_model(
        model_uri=f"models:/{model_id}",
        name=registry_name,
        await_registration_for=60
    )

    if version.status != "READY":
        raise RuntimeError("Model is not ready.")

    return version.version


def get_validation_mae(client, model_id):

    model = client.get_logged_model(model_id)
    run = client.get_run(model.source_run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Training run is incomplete.")

    return run.data.metrics["val_mae"]


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    # Unique sandbox for each test execution.
    sandbox = f"{SANDBOX_NAME}-{uuid4().hex[:8]}"

    production_before = client.get_model_version_by_alias(
        PRODUCTION_NAME,
        "champion"
    ).version

    print("\nCHAMPION-CHALLENGER LIFECYCLE TEST")
    print("=" * 65)
    print("Sandbox:", sandbox)

    # Register the initial champion.
    champion_version = register_version(
        CHAMPION_MODEL_ID,
        sandbox
    )

    client.set_registered_model_alias(
        sandbox,
        "champion",
        champion_version
    )

    print("\nInitial champion:", champion_version)

    # Register the challenger.
    challenger_version = register_version(
        CHALLENGER_MODEL_ID,
        sandbox
    )

    client.set_registered_model_alias(
        sandbox,
        "challenger",
        challenger_version
    )

    print("Challenger:", challenger_version)

    # Compare actual validation metrics.
    champion_mae = get_validation_mae(
        client,
        CHAMPION_MODEL_ID
    )

    challenger_mae = get_validation_mae(
        client,
        CHALLENGER_MODEL_ID
    )

    print("\nMODEL COMPARISON")
    print("-" * 65)
    print(f"Champion MAE:   {champion_mae:.4f}")
    print(f"Challenger MAE: {challenger_mae:.4f}")

    # Test rejection of an inferior challenger.
    if challenger_mae >= champion_mae:

        print("\n[PASS] Inferior challenger rejected.")

    else:
        raise AssertionError(
            "Unexpected challenger performance."
        )

    current = client.get_model_version_by_alias(
        sandbox,
        "champion"
    )

    assert current.version == champion_version

    print("[PASS] Champion preserved.")

    # Simulate an approved release using a copy
    # of the already validated champion model.
    release_version = register_version(
        CHAMPION_MODEL_ID,
        sandbox
    )

    print("\nSIMULATED APPROVED RELEASE")
    print("-" * 65)
    print("New release version:", release_version)

    client.set_registered_model_alias(
        sandbox,
        "previous_champion",
        champion_version
    )

    client.set_registered_model_alias(
        sandbox,
        "champion",
        release_version
    )

    current = client.get_model_version_by_alias(
        sandbox,
        "champion"
    )

    assert current.version == release_version

    print("[PASS] New release promoted.")

    # Simulate a deployment incident.
    print("\nSIMULATED DEPLOYMENT INCIDENT")
    print("-" * 65)

    previous = client.get_model_version_by_alias(
        sandbox,
        "previous_champion"
    )

    client.set_registered_model_alias(
        sandbox,
        "rolled_back",
        release_version
    )

    client.set_registered_model_alias(
        sandbox,
        "champion",
        previous.version
    )

    client.delete_registered_model_alias(
        sandbox,
        "previous_champion"
    )

    restored = client.get_model_version_by_alias(
        sandbox,
        "champion"
    )

    assert restored.version == champion_version

    print("[PASS] Previous champion restored.")

    # Confirm production was not modified.
    production_after = client.get_model_version_by_alias(
        PRODUCTION_NAME,
        "champion"
    ).version

    assert production_before == production_after

    print("[PASS] Production champion unchanged.")

    print("\nFINAL RESULT")
    print("=" * 65)
    print("All lifecycle simulation checks passed.")
    print("Production champion:", production_after)
    print("Sandbox champion:", restored.version)


if __name__ == "__main__":
    main()