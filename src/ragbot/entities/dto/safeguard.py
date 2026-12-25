from pydantic import BaseModel
from typing import Literal


class SafeguardDecision(BaseModel):
    violation: Literal[0, 1]
    category: str | None
    rationale: str | None
