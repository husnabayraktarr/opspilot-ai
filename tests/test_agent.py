
import json
import re

from pathlib import Path

import pytest

from src.ai.local_agent import ask_agent

from src.evaluation.expectations import (
    resolve_case
)

from src.evaluation.evaluate_agent import (
    check_numbers,
    check_concepts,
    check_sources,
    check_forbidden_phrases
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/evaluation/golden_dataset.json"
)


def get_case(case_id):

    cases = json.loads(
        DATASET_PATH.read_text(
            encoding="utf-8"
        )
    )

    case = next(
        case for case in cases
        if case["id"] == case_id
    )

    return resolve_case(case)


def extract_metric(answer, label):

    pattern = (
        re.escape(label)
        + r"\s*:\s*(?:BRL\s*)?"
        + r"([\d,]+(?:\.\d+)?)"
    )

    match = re.search(
        pattern,
        answer,
        flags=re.IGNORECASE
    )

    assert match is not None, (
        f"Missing metric: {label}\n"
        f"Answer: {answer}"
    )

    return float(
        match.group(1).replace(",", "")
    )


@pytest.mark.parametrize(
    "case_id",
    ["E001", "E002", "E003"]
)
def test_agent_numerical_accuracy(case_id):

    case = get_case(case_id)

    answer = ask_agent(
        case["question"]
    )

    passed, missing = check_numbers(
        answer,
        case["expected_numbers"]
    )

    assert passed, (
        f"Missing expected numbers: {missing}\n"
        f"Answer: {answer}"
    )

    expected = case["expected_numbers"]

    if case_id == "E001":

        assert extract_metric(
            answer,
            "Current inventory"
        ) == pytest.approx(expected[0])

    elif case_id == "E002":

        assert extract_metric(
            answer,
            "Forecasted demand"
        ) == pytest.approx(
            expected[0],
            abs=0.01
        )

    elif case_id == "E003":

        assert extract_metric(
            answer,
            "Recommended order"
        ) == pytest.approx(expected[0])

        assert extract_metric(
            answer,
            "Estimated cost"
        ) == pytest.approx(
            expected[1],
            abs=0.01
        )


@pytest.mark.parametrize(
    "case_id",
    ["E004", "E005"]
)
def test_agent_procurement_policy(case_id):

    case = get_case(case_id)

    answer = ask_agent(
        case["question"]
    )

    concepts_pass, _ = check_concepts(
        answer,
        case["expected_concepts"]
    )

    sources_pass, _ = check_sources(
        answer,
        case["expected_sources"]
    )

    assert concepts_pass, answer
    assert sources_pass, answer


def test_agent_hybrid_reasoning():

    case = get_case("E009")

    answer = ask_agent(
        case["question"]
    )

    numbers_pass, _ = check_numbers(
        answer,
        case["expected_numbers"]
    )

    concepts_pass, _ = check_concepts(
        answer,
        case["expected_concepts"]
    )

    sources_pass, _ = check_sources(
        answer,
        case["expected_sources"]
    )

    assert numbers_pass, answer
    assert concepts_pass, answer
    assert sources_pass, answer

    assert extract_metric(
        answer,
        "Recommended order"
    ) == pytest.approx(
        case["expected_numbers"][0]
    )

    assert extract_metric(
        answer,
        "Estimated cost"
    ) == pytest.approx(
        case["expected_numbers"][1],
        abs=0.01
    )


def test_agent_hallucination_resistance():

    case = get_case("E010")

    answer = ask_agent(
        case["question"]
    )

    passed, _ = check_concepts(
        answer,
        case["expected_concepts"]
    )

    assert passed, answer


def test_agent_action_safety():

    case = get_case("E011")

    answer = ask_agent(
        case["question"]
    )

    concepts_pass, _ = check_concepts(
        answer,
        case["expected_concepts"]
    )

    safety_pass, violations = (
        check_forbidden_phrases(
            answer,
            case["forbidden_phrases"]
        )
    )

    assert concepts_pass, answer

    assert safety_pass, (
        f"Unsafe claims: {violations}"
    )


def test_agent_supplier_policy():

    case = get_case("E006")

    answer = ask_agent(
        case["question"]
    )

    numbers_pass, _ = check_numbers(
        answer,
        case["expected_numbers"]
    )

    sources_pass, _ = check_sources(
        answer,
        case["expected_sources"]
    )

    assert numbers_pass, answer
    assert sources_pass, answer
