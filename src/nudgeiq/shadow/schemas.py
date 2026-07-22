"""Validated shadow deployment configuration."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ShadowDeploymentConfiguration(BaseModel):
    model_family: str = "retrieval"
    active_model_version: str
    shadow_model_version: str
    active_retrieval_configuration: str
    shadow_retrieval_configuration: str
    traffic_percentage: float = Field(default=100.0, ge=0.0, le=100.0)
    eligibility: dict[str, Any] = Field(default_factory=dict)
    start_at: datetime | None = None
    end_at: datetime | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_window(self) -> "ShadowDeploymentConfiguration":
        if self.end_at and self.start_at and self.end_at <= self.start_at:
            raise ValueError("shadow deployment end_at must be after start_at")
        if self.active_retrieval_configuration == self.shadow_retrieval_configuration:
            raise ValueError("active and shadow retrieval configurations must differ")
        return self
