
import logging
import time
from uuid import uuid4

from src.ai.local_agent import ask_agent
from src.api.schemas.assistant import (
    AssistantRequest,
    AssistantResponse
)


logger = logging.getLogger(__name__)


class AssistantServiceError(Exception):
    pass


def generate_answer(
    request: AssistantRequest
) -> AssistantResponse:

    request_id = str(uuid4())

    start_time = time.perf_counter()

    try:

        answer = ask_agent(request.question)

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Invalid assistant response.")

        elapsed = time.perf_counter() - start_time

        logger.info(
            "Assistant request completed: %s",
            request_id
        )

        return AssistantResponse(
            request_id=request_id,
            question=request.question,
            answer=answer.strip(),
            response_time_seconds=round(elapsed, 4),
            advisory_only=True,
            purchase_execution_allowed=False
        )

    except Exception as error:

        logger.exception(
            "Assistant request failed: %s",
            request_id
        )

        raise AssistantServiceError(
            "Unable to generate assistant response."
        ) from error
