from pydantic import BaseModel
from typing import List


class HealthResponse(BaseModel):
    status: str
    model: str


class EmbedResponse(BaseModel):
    dimension: int
    embedding: List[float]


class ErrorResponse(BaseModel):
    error: str