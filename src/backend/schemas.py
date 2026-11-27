# SortSmart - COMP258 Neural Networks Group Project
# Member 3: Amirreza Naseri Dalfard - Backend & Model-Persistence Engineer
#
# Response formats. These are the API contract shared with
# Member 4 (frontend) and Member 5 (GenAI).

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    # allow field names that start with "model_"
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(examples=["ok"])
    model_loaded: bool
    model_file: str = Field(examples=["sortsmart.keras"])
    input_size: list[int] | None = Field(default=None, examples=[[224, 224]])
    classes: list[str]


class PredictionResponse(BaseModel):
    # "class" is a Python keyword, so the field is named predicted_class
    # and sent in JSON as "class".
    model_config = ConfigDict(populate_by_name=True)

    predicted_class: str = Field(alias="class", examples=["plastic"])
    confidence: float = Field(ge=0.0, le=1.0, examples=[0.94])
    low_confidence: bool = Field(examples=[False])
    low_confidence_threshold: float = Field(examples=[0.6])
    probabilities: dict[str, float]


class ErrorResponse(BaseModel):
    detail: str
