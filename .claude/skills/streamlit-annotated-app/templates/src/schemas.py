"""Shape of the LLM output. The API validates the response against this model."""

from pydantic import BaseModel, Field


class Highlight(BaseModel):
    fragment: str = Field(description="Exact text copied verbatim from the input")
    label: str = Field(description="One of the allowed labels")


class Analysis(BaseModel):
    is_valid_input: bool = Field(description="False if the input is not the expected kind of text")
    summary: str
    highlights: list[Highlight]
