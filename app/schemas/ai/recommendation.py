import uuid

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    room_scan_id: uuid.UUID | None = Field(
        default=None, description="If omitted, room_dimensions/free_floor_area_m2 must be provided directly"
    )
    detected_furniture: list[str] = Field(default_factory=list)
    room_width_m: float | None = None
    room_length_m: float | None = None
    free_floor_area_m2: float | None = None
    dominant_colors: list[str] = Field(default_factory=list)
    style_preference: str | None = None
    budget_max: float | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class RecommendedProduct(BaseModel):
    product_id: uuid.UUID
    product_name: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(description="Natural-language reason this product fits the room")
    retrieval_score: float = Field(description="Raw FAISS similarity score, pre-LLM re-ranking")


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendedProduct]
    query_summary: str = Field(description="How the RAG query was constructed, for debugging/UI display")
