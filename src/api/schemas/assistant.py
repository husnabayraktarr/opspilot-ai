
from pydantic import BaseModel, Field, field_validator


class AssistantRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Business question for OpsPilot AI"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class AssistantResponse(BaseModel):

    request_id: str

    question: str

    answer: str

    response_time_seconds: float

    advisory_only: bool = True

    purchase_execution_allowed: bool = False
