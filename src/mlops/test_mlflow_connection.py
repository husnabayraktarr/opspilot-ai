
import mlflow

from src.mlops.config import (
    TRACKING_URI,
    EXPERIMENT_NAME
)


def test_connection():

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    with mlflow.start_run(
        run_name="connection-test"
    ) as run:

        mlflow.log_param(
            "environment",
            "local"
        )

        mlflow.log_param(
            "project",
            "OpsPilot AI"
        )

        mlflow.log_metric(
            "connection_success",
            1.0
        )

        mlflow.set_tag(
            "run_type",
            "smoke_test"
        )

        mlflow.log_text(
            "MLflow connection successful.",
            "connection_report.txt"
        )

        print("\nMLflow connection successful!")

        print(
            "Experiment ID:",
            experiment.experiment_id
        )

        print(
            "Run ID:",
            run.info.run_id
        )

        print(
            "Tracking URI:",
            mlflow.get_tracking_uri()
        )


if __name__ == "__main__":

    test_connection()
