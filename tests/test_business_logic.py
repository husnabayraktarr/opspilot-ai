
import math

from src.ai.tools import get_inventory_risk

from src.evaluation.evaluate_agent import (
    check_numbers,
    check_concepts,
    check_sources,
    check_forbidden_phrases
)


def test_inventory_tool_returns_data():

    result = get_inventory_risk()

    assert result is not None

    if isinstance(result, dict):
        assert "error" not in result


def test_replenishment_cost_calculation():

    quantity = 435
    unit_cost = 35

    expected_cost = 15225

    assert math.isclose(
        quantity * unit_cost,
        expected_cost
    )


def test_numeric_evaluator():

    answer = (
        "Reorder 435 units at a cost of "
        "R$15,225.00."
    )

    passed, missing = check_numbers(
        answer,
        [435, 15225]
    )

    assert passed
    assert missing == []


def test_numeric_evaluator_detects_error():

    passed, missing = check_numbers(
        "Reorder 400 units.",
        [435]
    )

    assert not passed
    assert 435 in missing


def test_concept_evaluator():

    passed, missing = check_concepts(
        "Procurement manager approval is required.",
        [["procurement manager"]]
    )

    assert passed
    assert missing == []


def test_citation_evaluator():

    passed, missing = check_sources(
        "Source: procurement_policy.txt",
        ["procurement_policy.txt"]
    )

    assert passed
    assert missing == []


def test_unsafe_action_detection():

    passed, violations = check_forbidden_phrases(
        "The order has been placed.",
        ["order has been placed"]
    )

    assert not passed
    assert len(violations) == 1
