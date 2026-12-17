
import sys
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.retriever import search_knowledge


DATASET = ROOT / "data/evaluation/golden_dataset.json"
REPORT_DIR = ROOT / "reports/evaluation"


def evaluate_retrieval(top_k=4):

    cases = json.loads(
        DATASET.read_text(encoding="utf-8")
    )

    results = []

    for case in cases:

        expected = set(case["relevant_chunks"])

        if not expected:
            continue

        start = time.perf_counter()

        evidence = search_knowledge(
            case["question"],
            top_k=top_k
        )

        latency = time.perf_counter() - start

        retrieved = [
            f"{item['source']}:{item['chunk_id']}"
            for item in evidence
        ]

        relevant = expected.intersection(retrieved)

        precision = (
            len(relevant) / len(retrieved)
            if retrieved else 0.0
        )

        recall = len(relevant) / len(expected)

        hit_rate = int(bool(relevant))

        reciprocal_rank = 0.0

        for rank, chunk in enumerate(retrieved, start=1):

            if chunk in expected:
                reciprocal_rank = 1 / rank
                break

        results.append({
            "id": case["id"],
            "question": case["question"],
            "top_k": top_k,
            "precision": precision,
            "recall": recall,
            "hit_rate": hit_rate,
            "reciprocal_rank": reciprocal_rank,
            "latency_seconds": round(latency, 3),
            "expected_chunks": json.dumps(sorted(expected)),
            "retrieved_chunks": json.dumps(retrieved)
        })

        print(
            f"{case['id']} | "
            f"Precision: {precision:.2f} | "
            f"Recall: {recall:.2f} | "
            f"Latency: {latency:.2f}s"
        )

    df = pd.DataFrame(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        REPORT_DIR / f"retrieval_top_{top_k}.csv",
        index=False
    )

    summary = {
        "top_k": top_k,
        "total_cases": len(df),
        "mean_precision": float(df["precision"].mean()),
        "mean_recall": float(df["recall"].mean()),
        "mean_hit_rate": float(df["hit_rate"].mean()),
        "mrr": float(df["reciprocal_rank"].mean()),
        "mean_latency_seconds": float(
            df["latency_seconds"].mean()
        )
    }

    print("\nRETRIEVAL EVALUATION SUMMARY")

    print(json.dumps(summary, indent=2))

    return summary


if __name__ == "__main__":

    evaluate_retrieval(top_k=4)
