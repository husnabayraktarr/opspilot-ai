
from fastapi import APIRouter, HTTPException

from src.api.schemas.assistant import (
    AssistantRequest,
    AssistantResponse
)

from src.api.services.assistant_service import (
    generate_answer,
    AssistantServiceError
)


router = APIRouter(
    prefix="/assistant",
    tags=["AI Assistant"]
)


@router.post(
    "/query",
    response_model=AssistantResponse,
    summary="Ask OpsPilot AI a business question"
)
def query_assistant(
    request: AssistantRequest
) -> AssistantResponse:

    try:

        return generate_answer(request)

    except AssistantServiceError as error:

        raise HTTPException(
            status_code=500,
            detail="Unable to generate assistant response."
        ) from error
