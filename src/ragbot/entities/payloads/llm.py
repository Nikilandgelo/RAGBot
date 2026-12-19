from pydantic import BaseModel, Field


class LLMPayload(BaseModel):
    query: str = Field(max_length=35_000)
