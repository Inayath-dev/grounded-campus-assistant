"""Validate the model's response before using any of it."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["answered", "not_found", "off_topic", "unsafe", "injection",
                 "invalid_input", "error"]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "not_found", "off_topic", "unsafe", "injection"]
    sources: list[str] = Field(max_length=3)

    @model_validator(mode="after")
    def check_sources(self):
        if self.status == "answered" and not self.sources:
            raise ValueError("An answer needs a source.")
        if self.status != "answered" and self.sources:
            raise ValueError("Refusals cannot have sources.")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("Duplicate sources.")
        return self


class Result(BaseModel):
    status: Status
    answer: str
    sources: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)
    error: str | None = None
