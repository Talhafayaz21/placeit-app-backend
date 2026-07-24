"""
LLM-based recommendation explanation generator.

── Honest status: partially unverified ────────────────────────────────
The actual API call to an OpenAI-compatible endpoint has never been
made from this sandbox (no network access to api.openai.com or any
self-hosted equivalent). The prompt construction and response-parsing
logic below ARE independently tested (see tests/test_llm_recommender.py)
by injecting a fake client, so that part is verified; only the live
network call itself is not.
"""

import json

from openai import OpenAI

from app.core.config import get_settings
from app.models.product import Product
from app.schemas.ai.recommendation import RecommendationRequest, RecommendedProduct


def build_recommendation_prompt(
    request: RecommendationRequest, candidates: list[tuple[Product, float]]
) -> str:
    """Builds the prompt given to the LLM: room context + the RAG-retrieved
    candidate products (with their retrieval scores) it should choose
    from and explain - NOT an open-ended "suggest anything" prompt,
    since we want the LLM re-ranking/explaining real catalog items, not
    hallucinating products that don't exist.
    """
    room_context = {
        "detected_furniture": request.detected_furniture,
        "room_width_m": request.room_width_m,
        "room_length_m": request.room_length_m,
        "free_floor_area_m2": request.free_floor_area_m2,
        "dominant_colors": request.dominant_colors,
        "style_preference": request.style_preference,
        "budget_max": request.budget_max,
    }

    candidate_list = [
        {
            "product_id": str(product.id),
            "name": product.name,
            "brand": product.brand,
            "price": float(product.price),
            "style_tags": product.style_tags,
            "colors": product.colors,
            "width_m": float(product.width_m),
            "depth_m": float(product.depth_m),
            "retrieval_score": round(score, 4),
        }
        for product, score in candidates
    ]

    return (
        "You are an interior design assistant for PlaceIt AI. Given the "
        "room context and a shortlist of candidate furniture (already "
        "filtered by budget and retrieved by similarity search), choose "
        "which candidates best fit this room and explain why in one or "
        "two sentences each.\n\n"
        f"Room context:\n{json.dumps(room_context, indent=2)}\n\n"
        f"Candidates:\n{json.dumps(candidate_list, indent=2)}\n\n"
        "Respond ONLY with a JSON array, one object per candidate you "
        "recommend (you may omit poor fits), each shaped exactly as:\n"
        '{"product_id": "...", "confidence_score": 0.0-1.0, "explanation": "..."}\n'
        "Do not include any text outside the JSON array."
    )


def parse_llm_response(
    raw_response: str, candidates: list[tuple[Product, float]]
) -> list[RecommendedProduct]:
    """Parses the LLM's JSON response and cross-references it against
    the candidate list (so a hallucinated product_id that wasn't in the
    candidates gets dropped rather than silently trusted)."""
    candidates_by_id = {str(product.id): (product, score) for product, score in candidates}

    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return []  # malformed response - caller falls back to raw retrieval order

    if not isinstance(parsed, list):
        return []

    results: list[RecommendedProduct] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        product_id = entry.get("product_id")
        match = candidates_by_id.get(str(product_id))
        if match is None:
            continue  # LLM referenced a product not in our candidate set - skip it

        product, retrieval_score = match
        confidence = entry.get("confidence_score", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.5

        results.append(
            RecommendedProduct(
                product_id=product.id,
                product_name=product.name,
                confidence_score=confidence,
                explanation=str(entry.get("explanation", "")).strip() or "A good fit for this room.",
                retrieval_score=retrieval_score,
            )
        )

    return results


class LlmRecommender:
    def __init__(self, client: OpenAI | None = None):
        settings = get_settings()
        self.model_name = settings.LLM_MODEL_NAME
        self._client = client or OpenAI(
            api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL
        )

    def recommend(
        self, request: RecommendationRequest, candidates: list[tuple[Product, float]]
    ) -> list[RecommendedProduct]:
        if not candidates:
            return []

        prompt = build_recommendation_prompt(request, candidates)

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )
        raw_content = response.choices[0].message.content or ""

        recommendations = parse_llm_response(raw_content, candidates)
        if not recommendations:
            # LLM call failed to produce usable output - fall back to
            # raw retrieval order rather than returning nothing, since a
            # degraded recommendation is better than none for the user.
            return [
                RecommendedProduct(
                    product_id=product.id,
                    product_name=product.name,
                    confidence_score=round(min(1.0, max(0.0, score)), 2),
                    explanation="Matches your room's style and available space.",
                    retrieval_score=score,
                )
                for product, score in candidates[: request.top_k]
            ]

        return recommendations[: request.top_k]
