from typing import Any, Optional

from pydantic import BaseModel, Field


class ToolParameter(BaseModel):
    name: str
    type: str = "string"
    required: bool = True
    enum: Optional[list[str]] = None
    description: str = ""


class Tool(BaseModel):
    name: str
    description: str
    parameters: list[ToolParameter] = Field(default_factory=list)


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    tools: list[Tool] = Field(..., min_length=1, description="Tools available for this turn")
    max_new_tokens: int = Field(default=256, ge=1, le=1024)


class GenerateResponse(BaseModel):
    # The parsed action, one of: {"type":"call","name","arguments"} /
    # {"type":"answer","response"} / {"type":"clarify","clarify"}. Null if the
    # model produced output that didn't match the contract (see `raw`).
    action: Optional[dict[str, Any]]
    raw: str
    model_id: str
    input_tokens: int
    output_tokens: int


class HealthResponse(BaseModel):
    status: str
    model_id: str
    adapter_loaded: bool
