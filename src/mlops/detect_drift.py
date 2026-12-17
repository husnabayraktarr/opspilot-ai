
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from src.ml.build_features import FEATURES

from src.mlops.monitoring_config import (
    FEATURE_PATH,
    REPORT_DIR,
    REFERENCE_START,
    REFERENCE_END,
    RECENT_START,
    RECENT_END,
    PSI_WARNING,
    PSI_CRITICAL,
    KS_ALPHA,
    MIN_SAMPLE_SIZE
)


def validate_sample(values):

    values = np.asarray(values, dtype=float)

    if len(values) < MIN_SAMPLE_SIZE:
        raise ValueError("Insufficient sample size.")

    if not np.isfinite(values).all():
        raise ValueError("Invalid sample values.")

    return values


def calculate_psi(reference, recent, bins=10):

    reference = validate_sample(reference)
    recent = validate_sample(recent)

    unique_values = np.unique(reference)

    # Handle constant and low-cardinality features.
    if len(unique_values) <= bins:

        categories = np.union1d(
            reference,
            recent
        )

        expected = np.array([
            np.mean(reference == value)
            for value in categories
        ])

        actual = np.array([
            np.mean(recent == value)
            for value in categories
        ])

    else:

        boundaries = np.unique(
            np.quantile(
                reference,
                np.linspace(0, 1, bins + 1)
            )
        )

        boundaries[0] = -np.inf
        boundaries[-1] = np.inf

        expected = np.histogram(
            reference,
            bins=boundaries
        )[0] / len(reference)

        actual = np.histogram(
            recent,
            bins=boundaries
        )[0] / len(recent)

    # Avoid division by zero and log(0).
    epsilon = 1e-6

    expected = np.maximum(expected, epsilon)
    actual = np.maximum(actual, epsilon)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


def drift_status(psi):

    if psi >= PSI_CRITICAL:
        return "CRITICAL"

    if psi >= PSI_WARNING:
        return "WARNING"

    return "HEALTHY"


def compare_distributions(
    reference,
    recent,
    feature_name
):

    reference = validate_sample(reference)
    recent = validate_sample(recent)

    psi = calculate_psi(
        reference,
        recent
    )

    ks = ks_2samp(
        reference,
        recent
    )

    return {
        "feature": feature_name,
        "reference_count": len(reference),
        "recent_count": len(recent),
        "reference_mean": float(reference.mean()),
        "recent_mean": float(recent.mean()),
        "reference_std": float(reference.std()),
        "recent_std": float(recent.std()),
        "psi": psi,
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "ks_drift_detected": bool(
            ks.pvalue < KS_ALPHA
        ),
        "status": drift_status(psi)
    }


def detect_feature_drift():

    df = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["order_date"]
    )

    required = ["order_date"] + FEATURES

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["order_date"].duplicated().any():
        raise ValueError("Duplicate feature dates.")

    reference = df[
        df["order_date"].between(
            REFERENCE_START,
            REFERENCE_END
        )
    ]

    recent = df[
        df["order_date"].between(
            RECENT_START,
            RECENT_END
        )
    ]

    results = []

    for feature in FEATURES:

        result = compare_distributions(
            reference[feature],
            recent[feature],
            feature
        )

        results.append(result)

    return pd.DataFrame(results)


def main():

    results = detect_feature_drift()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = REPORT_DIR / "feature_drift.csv"

    results.to_csv(
        output,
        index=False
    )

    print("\nFEATURE DRIFT MONITORING")
    print("=" * 75)

    columns = [
        "feature",
        "reference_mean",
        "recent_mean",
        "psi",
        "ks_pvalue",
        "status"
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nDRIFT SUMMARY")
    print("-" * 75)

    print(
        results["status"]
        .value_counts()
        .to_string()
    )

    print(f"\nReport saved: {output}")


if __name__ == "__main__":
    main()
