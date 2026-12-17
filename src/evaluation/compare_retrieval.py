
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate_retrieval import (
    evaluate_retrieval
)


def compare_retrieval():

    results = []

    for top_k in [1, 2, 3, 4, 6, 8]:

        print(f"\nEvaluating top_k={top_k}")

        summary = evaluate_retrieval(
            top_k=top_k
        )

        precision = summary["mean_precision"]
        recall = summary["mean_recall"]

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        summary["f1"] = f1

        results.append(summary)

    df = pd.DataFrame(results)

    df = df.sort_values(
        ["f1", "mean_recall"],
        ascending=False
    )

    report_dir = ROOT / "reports/evaluation"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        report_dir / "retrieval_comparison.csv",
        index=False
    )

    print("\nRETRIEVAL EXPERIMENT RESULTS")

    print(df.to_string(index=False))

    print("\nBest configuration by F1:")

    print(df.iloc[0].to_string())


if __name__ == "__main__":

    compare_retrieval()
