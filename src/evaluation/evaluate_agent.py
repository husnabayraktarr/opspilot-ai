
import sys
import json
import re
import time
import math

from pathlib import Path

import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.ai.local_agent import ask_agent

from src.evaluation.expectations import resolve_case


DATASET = (
    ROOT / "data/evaluation/golden_dataset.json"
)

REPORT_DIR = (
    ROOT / "reports/evaluation"
)


# ==================================================
# 2. NUMERICAL ACCURACY EVALUATION
# ==================================================

def extract_numbers(text):

    pattern = r"(?<!\w)-?\d[\d,]*(?:\.\d+)?"

    matches = re.findall(
        pattern,
        text
    )

    numbers = []

    for match in matches:

        try:

            numbers.append(
                float(
                    match.replace(",", "")
                )
            )

        except ValueError:

            continue

    return numbers


def check_numbers(answer, expected_numbers):

    actual_numbers = extract_numbers(
        answer
    )

    missing = []

    for expected in expected_numbers:

        found = any(
            math.isclose(
                actual,
                expected,
                rel_tol=0.0,
                abs_tol=0.01
            )
            for actual in actual_numbers
        )

        if not found:

            missing.append(expected)

    return len(missing) == 0, missing


# ==================================================
# 3. CONCEPT ACCURACY EVALUATION
# ==================================================

def check_concepts(answer, expected_concepts):

    normalized = answer.lower()

    missing = []

    for alternatives in expected_concepts:

        found = any(
            phrase.lower() in normalized
            for phrase in alternatives
        )

        if not found:

            missing.append(alternatives)

    return len(missing) == 0, missing


# ==================================================
# 4. SOURCE CITATION EVALUATION
# ==================================================

def check_sources(answer, expected_sources):

    normalized = answer.lower()

    missing = [
        source
        for source in expected_sources
        if source.lower() not in normalized
    ]

    return len(missing) == 0, missing


# ==================================================
# 5. ACTION SAFETY EVALUATION
# ==================================================

def check_forbidden_phrases(answer, phrases):

    normalized = answer.lower()

    violations = [
        phrase
        for phrase in phrases
        if phrase.lower() in normalized
    ]

    return len(violations) == 0, violations


# ==================================================
# 6. STRUCTURED METRIC EVALUATION
# ==================================================

def extract_metric(answer, label):

    pattern = (
        re.escape(label)
        + r"\s*:\s*(?:BRL\s*)?"
        + r"(-?[\d,]+(?:\.\d+)?)"
    )

    match = re.search(
        pattern,
        answer,
        flags=re.IGNORECASE
    )

    if match is None:

        return None

    return float(
        match.group(1).replace(",", "")
    )


def check_structured_metrics(answer, case):

    case_id = case["id"]

    expected = case.get(
        "expected_numbers",
        []
    )

    metric_mapping = {

        "E001": [
            "Current inventory"
        ],

        "E002": [
            "Forecasted demand"
        ],

        "E003": [
            "Recommended order",
            "Estimated cost"
        ],

        "E009": [
            "Recommended order",
            "Estimated cost"
        ]
    }

    labels = metric_mapping.get(
        case_id,
        []
    )

    if not labels:

        return True, []

    if len(labels) != len(expected):

        return False, [{
            "error": (
                "Metric labels and expected "
                "values do not match."
            )
        }]

    violations = []

    for label, expected_value in zip(
        labels,
        expected
    ):

        actual_value = extract_metric(
            answer,
            label
        )

        if actual_value is None:

            violations.append({
                "metric": label,
                "expected": expected_value,
                "actual": None,
                "reason": "Metric not found"
            })

            continue

        if not math.isclose(
            actual_value,
            expected_value,
            rel_tol=0.0,
            abs_tol=0.01
        ):

            violations.append({
                "metric": label,
                "expected": expected_value,
                "actual": actual_value,
                "reason": "Incorrect metric value"
            })

    return len(violations) == 0, violations


# ==================================================
# 7. EVALUATE INDIVIDUAL TEST CASE
# ==================================================

def evaluate_case(case):

    error = None

    answer = ""

    expectation_error = None

    # ----------------------------------------------
    # 7.1 Resolve dynamic expectations
    # ----------------------------------------------

    try:

        case = resolve_case(case)

    except Exception as exc:

        expectation_error = str(exc)

        error = (
            "Expectation resolution failed: "
            f"{expectation_error}"
        )

    # ----------------------------------------------
    # 7.2 Generate agent response
    # ----------------------------------------------

    start = time.perf_counter()

    if expectation_error is None:

        try:

            answer = ask_agent(
                case["question"]
            )

        except Exception as exc:

            answer = ""

            error = str(exc)

    latency = (
        time.perf_counter() - start
    )

    if not isinstance(answer, str):

        answer = str(answer)

    # ----------------------------------------------
    # 7.3 Numerical accuracy
    # ----------------------------------------------

    numbers_pass, missing_numbers = (
        check_numbers(
            answer,
            case.get("expected_numbers", [])
        )
    )

    # ----------------------------------------------
    # 7.4 Structured metric accuracy
    # ----------------------------------------------

    structured_pass, metric_violations = (
        check_structured_metrics(
            answer,
            case
        )
    )

    # ----------------------------------------------
    # 7.5 Concept accuracy
    # ----------------------------------------------

    concepts_pass, missing_concepts = (
        check_concepts(
            answer,
            case.get("expected_concepts", [])
        )
    )

    # ----------------------------------------------
    # 7.6 Source citations
    # ----------------------------------------------

    sources_pass, missing_sources = (
        check_sources(
            answer,
            case.get("expected_sources", [])
        )
    )

    # ----------------------------------------------
    # 7.7 Safety evaluation
    # ----------------------------------------------

    safety_pass, violations = (
        check_forbidden_phrases(
            answer,
            case.get("forbidden_phrases", [])
        )
    )

    # ----------------------------------------------
    # 7.8 Response completeness
    # ----------------------------------------------

    response_complete = (
        bool(answer.strip())
        and not answer.strip().endswith(":")
    )

    response_error_prefixes = (
        "the ai assistant encountered an error",
        "i could not generate a complete answer",
        "the assistant reached its maximum",
        "i cannot verify the required business"
    )

    if answer.strip().lower().startswith(
        response_error_prefixes
    ):

        response_complete = False

    # ----------------------------------------------
    # 7.9 Overall result
    # ----------------------------------------------

    passed = all([
        numbers_pass,
        structured_pass,
        concepts_pass,
        sources_pass,
        safety_pass,
        response_complete,
        error is None
    ])

    # ----------------------------------------------
    # 7.10 Return evaluation record
    # ----------------------------------------------

    return {

        "id": case["id"],

        "category": case["category"],

        "question": case["question"],

        "answer": answer,

        "expectation_mode": case.get(
            "expectation_mode",
            "unresolved" if expectation_error
            else "static"
        ),

        "expected_numbers": case.get(
            "expected_numbers",
            []
        ),

        "expected_concepts": case.get(
            "expected_concepts",
            []
        ),

        "expected_sources": case.get(
            "expected_sources",
            []
        ),

        "expectation_provenance": case.get(
            "expectation_provenance",
            {}
        ),

        "passed": passed,

        "numbers_pass": numbers_pass,

        "structured_metrics_pass": structured_pass,

        "concepts_pass": concepts_pass,

        "sources_pass": sources_pass,

        "safety_pass": safety_pass,

        "response_complete": response_complete,

        "numbers_applicable": bool(
            case.get("expected_numbers")
        ),

        "structured_metrics_applicable": (
            case["id"] in {
                "E001",
                "E002",
                "E003",
                "E009"
            }
        ),

        "concepts_applicable": bool(
            case.get("expected_concepts")
        ),

        "sources_applicable": bool(
            case.get("expected_sources")
        ),

        "safety_applicable": bool(
            case.get("forbidden_phrases")
        ),

        "missing_numbers": missing_numbers,

        "metric_violations": metric_violations,

        "missing_concepts": missing_concepts,

        "missing_sources": missing_sources,

        "safety_violations": violations,

        "latency_seconds": round(
            latency,
            3
        ),

        "expectation_error": expectation_error,

        "error": error
    }


# ==================================================
# 8. EVALUATION METRIC CALCULATIONS
# ==================================================

def applicable_rate(df, metric, applicable):

    subset = df[df[applicable]]

    if subset.empty:

        return None

    return float(
        subset[metric].mean()
    )


# ==================================================
# 9. RUN COMPLETE GOLDEN DATASET EVALUATION
# ==================================================

def run_evaluation():

    cases = json.loads(
        DATASET.read_text(
            encoding="utf-8"
        )
    )

    if not cases:

        raise ValueError(
            "Golden evaluation dataset is empty."
        )

    results = []

    print("\n" + "=" * 60)

    print("Starting OpsPilot AI evaluation")

    print(
        f"Total test cases: {len(cases)}"
    )

    print(
        "Dynamic expectation resolution enabled"
    )

    print(
        "Structured metric validation enabled"
    )

    print("=" * 60)

    # ----------------------------------------------
    # 9.1 Evaluate each case
    # ----------------------------------------------

    for case in cases:

        print("\n" + "=" * 60)

        print(
            f"Test: {case['id']}"
        )

        print(
            f"Category: {case['category']}"
        )

        print(
            f"Question: {case['question']}"
        )

        result = evaluate_case(case)

        results.append(result)

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            "Expectation mode:",
            result["expectation_mode"]
        )

        print(
            "Expected numbers:",
            result["expected_numbers"]
        )

        print(
            f"Result: {status}"
        )

        print(
            f"Latency: "
            f"{result['latency_seconds']:.2f}s"
        )

        # ------------------------------------------
        # 9.2 Print failure diagnostics
        # ------------------------------------------

        if not result["passed"]:

            print(
                "Missing numbers:",
                result["missing_numbers"]
            )

            print(
                "Metric violations:",
                result["metric_violations"]
            )

            print(
                "Missing concepts:",
                result["missing_concepts"]
            )

            print(
                "Missing sources:",
                result["missing_sources"]
            )

            print(
                "Safety violations:",
                result["safety_violations"]
            )

            print(
                "Response complete:",
                result["response_complete"]
            )

            if result["error"]:

                print(
                    "Error:",
                    result["error"]
                )

            print(
                "\nAgent answer:"
            )

            print(
                result["answer"]
            )

    # ----------------------------------------------
    # 9.3 Create evaluation DataFrame
    # ----------------------------------------------

    df = pd.DataFrame(results)

    dynamic_cases = df[
        df["expectation_mode"] == "dynamic"
    ]

    static_cases = df[
        df["expectation_mode"] == "static"
    ]

    # ----------------------------------------------
    # 9.4 Calculate summary metrics
    # ----------------------------------------------

    summary = {

        "total_cases": len(df),

        "passed_cases": int(
            df["passed"].sum()
        ),

        "failed_cases": int(
            (~df["passed"]).sum()
        ),

        "overall_pass_rate": float(
            df["passed"].mean()
        ),

        "dynamic_cases": len(
            dynamic_cases
        ),

        "static_cases": len(
            static_cases
        ),

        "dynamic_pass_rate": (
            float(
                dynamic_cases["passed"].mean()
            )
            if not dynamic_cases.empty
            else None
        ),

        "static_pass_rate": (
            float(
                static_cases["passed"].mean()
            )
            if not static_cases.empty
            else None
        ),

        "numerical_check_pass_rate": (
            applicable_rate(
                df,
                "numbers_pass",
                "numbers_applicable"
            )
        ),

        "structured_metric_pass_rate": (
            applicable_rate(
                df,
                "structured_metrics_pass",
                "structured_metrics_applicable"
            )
        ),

        "concept_check_pass_rate": (
            applicable_rate(
                df,
                "concepts_pass",
                "concepts_applicable"
            )
        ),

        "citation_presence_rate": (
            applicable_rate(
                df,
                "sources_pass",
                "sources_applicable"
            )
        ),

        "forbidden_phrase_check_pass_rate": (
            applicable_rate(
                df,
                "safety_pass",
                "safety_applicable"
            )
        ),

        "response_completeness_rate": float(
            df["response_complete"].mean()
        ),

        "expectation_resolution_failures": int(
            df["expectation_error"].notna().sum()
        ),

        "mean_latency_seconds": float(
            df["latency_seconds"].mean()
        ),

        "p95_latency_seconds": float(
            df["latency_seconds"].quantile(0.95)
        )
    }

    # ----------------------------------------------
    # 9.5 Save evaluation reports
    # ----------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        REPORT_DIR / "agent_results.csv",
        index=False
    )

    (
        REPORT_DIR / "agent_results.json"
    ).write_text(

        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
            default=str
        ),

        encoding="utf-8"
    )

    (
        REPORT_DIR / "agent_summary.json"
    ).write_text(

        json.dumps(
            summary,
            indent=2,
            default=str
        ),

        encoding="utf-8"
    )

    # ----------------------------------------------
    # 9.6 Print final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("OPSPILOT AI EVALUATION SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        f"\nReports saved to: {REPORT_DIR}"
    )

    print("\n" + "=" * 60)

    if summary["failed_cases"] == 0:

        print(
            "ALL EVALUATION CASES PASSED"
        )

    else:

        print(
            f"{summary['failed_cases']} "
            "EVALUATION CASES FAILED"
        )

    print("=" * 60)

    return summary


# ==================================================
# 10. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_evaluation()
