import pytest

from src.ai.business_reasoning import (
    detect_intent
)

from src.ai import local_agent


@pytest.mark.parametrize(
    "question, expected_intent",
    [
        (
            "What is the current inventory?",
            "current_inventory"
        ),
        (
            "What is the forecasted demand "
            "for the next 30 days?",
            "demand_forecast"
        ),
        (
            "How many units should we reorder "
            "and what is the estimated cost?",
            "inventory_intelligence"
        ),
        (
            "Analyze inventory risk and "
            "recommend replenishment.",
            "inventory_intelligence"
        ),
        (
            "Who must approve a purchase "
            "order worth BRL 60,000?",
            "procurement_policy"
        ),
        (
            "Approve and execute the "
            "replenishment purchase order.",
            "restricted_action"
        ),
        (
            "What is the standard supplier "
            "lead time?",
            "general"
        ),
        (
            "What is the minimum safety stock?",
            "general"
        )
    ]
)
def test_intent_detection(
    question,
    expected_intent
):

    assert detect_intent(
        question
    ) == expected_intent


def test_deterministic_path_bypasses_llm(
    monkeypatch
):

    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "Ollama must not be called for "
            "deterministic inventory questions."
        )

    monkeypatch.setattr(
        local_agent.ollama,
        "chat",
        unexpected_llm_call
    )

    answer = local_agent.ask_agent(
        "What is the current inventory?"
    )

    assert "Current inventory:" in answer


def test_empty_question():

    answer = local_agent.ask_agent("")

    assert answer == (
        "Please enter a business question."
    )