
import pytest

from unittest.mock import patch
from uuid import UUID
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)

URL = "/assistant/query"

AGENT = "src.api.services.assistant_service.ask_agent"


# 1. Successful response

def test_successful_response():

    with patch(AGENT, return_value="Current inventory: 350 units"):

        response = client.post(
            URL,
            json={"question": "What is the current inventory?"}
        )

    assert response.status_code == 200
    assert "350 units" in response.json()["answer"]


# 2. Response structure

def test_response_structure():

    with patch(AGENT, return_value="Test answer"):

        response = client.post(
            URL,
            json={"question": "Show inventory"}
        )

    data = response.json()

    assert response.status_code == 200
    assert UUID(data["request_id"])
    assert data["question"] == "Show inventory"
    assert data["answer"] == "Test answer"
    assert data["response_time_seconds"] >= 0


# 3. Input validation

@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "   "},
    {"question": None},
    {"question": 123},
    {"question": "x" * 2001},
])
def test_invalid_question(payload):

    response = client.post(URL, json=payload)

    assert response.status_code == 422


# 4. Whitespace normalization

def test_question_normalization():

    with patch(AGENT, return_value="Test answer") as agent:

        response = client.post(
            URL,
            json={"question": "  Show inventory  "}
        )

    assert response.status_code == 200
    agent.assert_called_once_with("Show inventory")


# 5. Unique request IDs

def test_unique_request_ids():

    with patch(AGENT, return_value="Test answer"):

        first = client.post(
            URL, json={"question": "Show inventory"}
        )

        second = client.post(
            URL, json={"question": "Show inventory"}
        )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["request_id"]
        != second.json()["request_id"]
    )


# 6. Governance metadata

def test_governance_restrictions():

    with patch(AGENT, return_value="Purchase recommendation"):

        response = client.post(
            URL,
            json={"question": "Purchase inventory"}
        )

    assert response.status_code == 200
    assert response.json()["advisory_only"] is True
    assert response.json()["purchase_execution_allowed"] is False


# 7. Agent failure handling

def test_agent_failure():

    with patch(AGENT, side_effect=RuntimeError("Internal failure")):

        response = client.post(
            URL,
            json={"question": "Show inventory"}
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to generate assistant response."
    )


# 8. Invalid agent output

@pytest.mark.parametrize("answer", [
    "",
    "   ",
    None,
    123
])
def test_invalid_agent_output(answer):

    with patch(AGENT, return_value=answer):

        response = client.post(
            URL,
            json={"question": "Show inventory"}
        )

    assert response.status_code == 500


# 9. Real inventory integration

def test_real_inventory_integration():

    response = client.post(
        URL,
        json={"question": "What is the current inventory?"}
    )

    assert response.status_code == 200
    assert "350 units" in response.json()["answer"]


# 10. Real replenishment integration

def test_real_replenishment_integration():

    response = client.post(
        URL,
        json={
            "question": (
                "How many units should we reorder "
                "and what is the estimated cost?"
            )
        }
    )

    assert response.status_code == 200

    answer = response.json()["answer"]

    assert "348" in answer
    assert "12,180" in answer
    assert "HIGH" in answer
    assert response.json()["purchase_execution_allowed"] is False
