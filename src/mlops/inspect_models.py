
import mlflow
from mlflow import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "OpsPilot-Demand-Forecasting"


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError("Experiment not found.")

    print("\nEXPERIMENT")
    print("Name:", experiment.name)
    print("ID:", experiment.experiment_id)

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=30
    )

    print("\nRECENT TRAINING RUNS")

    for run in runs:

        print("-" * 60)
        print("Run name:", run.info.run_name)
        print("Run ID:", run.info.run_id)
        print("Status:", run.info.status)
        print("Metrics:", run.data.metrics)
        print("Parameters:", run.data.params)

    models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        max_results=50
    )

    print("\nLOGGED MODELS")

    for model in models:

        print("-" * 60)
        print("Name:", model.name)
        print("Model ID:", model.model_id)
        print("Status:", model.status)
        print("Source run:", model.source_run_id)
        print("Model URI:", f"models:/{model.model_id}")

        if model.source_run_id:

            run = client.get_run(model.source_run_id)

            print("Run name:", run.info.run_name)
            print("Run metrics:", run.data.metrics)


if __name__ == "__main__":
    main()
