
from src.mlops.quality_gates import (
    MODEL_NAME,
    get_client,
    get_alias
)


def show_model_status():

    client = get_client()

    registered_model = client.get_registered_model(
        MODEL_NAME
    )

    print("\nOPSPILOT MODEL REGISTRY")
    print("=" * 70)

    print(f"Model name: {registered_model.name}")
    print(f"Description: {registered_model.description}")

    aliases = [
        "candidate",
        "champion",
        "challenger",
        "previous_champion",
        "rolled_back"
    ]

    print("\nMODEL ALIASES")
    print("-" * 70)

    for alias in aliases:

        version = get_alias(client, alias)

        if version is None:

            print(f"{alias}: Not assigned")

        else:

            print(
                f"{alias}: Version {version.version}"
            )

    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}'"
    )

    print("\nREGISTERED VERSIONS")
    print("-" * 70)

    for version in sorted(
        versions,
        key=lambda item: int(item.version)
    ):

        print(f"\nVersion: {version.version}")
        print(f"Status: {version.status}")
        print(f"Aliases: {version.aliases}")
        print(f"Source run: {version.run_id}")

        if version.run_id:

            run = client.get_run(version.run_id)

            metrics = run.data.metrics

            print(
                "Algorithm:",
                run.data.params.get("algorithm")
            )

            for metric in [
                "val_mae",
                "val_rmse",
                "val_wape",
                "test_mae",
                "test_rmse",
                "test_wape"
            ]:

                if metric in metrics:

                    print(
                        f"{metric}: "
                        f"{metrics[metric]:.4f}"
                    )

    print("\nModel lifecycle inspection completed.")


if __name__ == "__main__":
    show_model_status()
