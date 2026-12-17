import pytest

from src.ai.policy_engine import (
    get_procurement_approvals,
    get_risk_review
)


@pytest.mark.parametrize(
    "cost, expected_approvals",
    [
        (0, []),
        (9999, []),
        (10000, []),
        (10000.01, ["Procurement manager"]),
        (12180, ["Procurement manager"]),
        (50000, ["Procurement manager"]),
        (
            50000.01,
            ["Procurement manager", "Finance director"]
        ),
        (
            60000,
            ["Procurement manager", "Finance director"]
        )
    ]
)
def test_procurement_approval_boundaries(
    cost,
    expected_approvals
):

    result = get_procurement_approvals(cost)

    assert (
        result["required_approvals"]
        == expected_approvals
    )

    assert (
        result["approval_required"]
        == bool(expected_approvals)
    )

    assert result["advisory_only"] is True
    assert result["execution_allowed"] is False


@pytest.mark.parametrize(
    "invalid_cost",
    [-1, float("nan"), float("inf")]
)
def test_invalid_order_cost(invalid_cost):

    with pytest.raises(ValueError):
        get_procurement_approvals(invalid_cost)


@pytest.mark.parametrize(
    "risk, role, deadline",
    [
        (
            "CRITICAL",
            "Supply chain director",
            "Immediately"
        ),
        (
            "HIGH",
            "Inventory manager",
            "Within 24 hours"
        ),
        (
            "MEDIUM",
            None,
            "Within three business days"
        ),
        (
            "LOW",
            None,
            "Routine monitoring"
        )
    ]
)
def test_risk_review(risk, role, deadline):

    result = get_risk_review(risk)

    assert result["risk_level"] == risk
    assert result["responsible_role"] == role
    assert result["deadline"] == deadline


def test_invalid_risk_level():

    with pytest.raises(ValueError):
        get_risk_review("UNKNOWN")


def test_procurement_and_risk_are_independent():

    procurement = get_procurement_approvals(12180)

    risk = get_risk_review("HIGH")

    assert procurement["required_approvals"] == [
        "Procurement manager"
    ]

    assert (
        risk["responsible_role"]
        == "Inventory manager"
    )

    assert (
        risk["responsible_role"]
        not in procurement["required_approvals"]
    )


def test_ai_cannot_execute_purchase():

    result = get_procurement_approvals(500)

    assert result["execution_allowed"] is False
    assert result["advisory_only"] is True