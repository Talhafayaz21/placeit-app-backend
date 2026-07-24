import json
import uuid
from types import SimpleNamespace

from app.ai.recommendation.llm_recommender import (
    LlmRecommender,
    build_recommendation_prompt,
    parse_llm_response,
)
from app.models.product import Product
from app.schemas.ai.recommendation import RecommendationRequest


def make_product(**overrides) -> Product:
    defaults = dict(
        id=uuid.uuid4(),
        name="Test Sofa",
        brand="Test Brand",
        image_url="https://example.com/x.jpg",
        price=500.0,
        style_tags=["scandinavian"],
        colors=["charcoal"],
        width_m=2.0,
        depth_m=0.9,
        height_m=0.85,
    )
    defaults.update(overrides)
    return Product(**defaults)


def test_build_recommendation_prompt_includes_room_context_and_candidates() -> None:
    request = RecommendationRequest(
        style_preference="scandinavian", budget_max=1000.0, dominant_colors=["charcoal"]
    )
    product = make_product()
    prompt = build_recommendation_prompt(request, [(product, 0.87)])

    assert "scandinavian" in prompt
    assert str(product.id) in prompt
    assert "Test Sofa" in prompt
    assert "0.87" in prompt
    assert "JSON array" in prompt


def test_parse_llm_response_valid_json() -> None:
    product = make_product()
    raw = json.dumps(
        [{"product_id": str(product.id), "confidence_score": 0.92, "explanation": "Great fit."}]
    )
    results = parse_llm_response(raw, [(product, 0.8)])

    assert len(results) == 1
    assert results[0].product_id == product.id
    assert results[0].confidence_score == 0.92
    assert results[0].explanation == "Great fit."
    assert results[0].retrieval_score == 0.8


def test_parse_llm_response_strips_markdown_code_fence() -> None:
    product = make_product()
    raw = (
        "```json\n"
        + json.dumps([{"product_id": str(product.id), "confidence_score": 0.7, "explanation": "Fits well."}])
        + "\n```"
    )
    results = parse_llm_response(raw, [(product, 0.5)])
    assert len(results) == 1
    assert results[0].explanation == "Fits well."


def test_parse_llm_response_drops_hallucinated_product_ids() -> None:
    real_product = make_product()
    fake_id = str(uuid.uuid4())
    raw = json.dumps(
        [
            {"product_id": str(real_product.id), "confidence_score": 0.9, "explanation": "Real one."},
            {"product_id": fake_id, "confidence_score": 0.9, "explanation": "Hallucinated."},
        ]
    )
    results = parse_llm_response(raw, [(real_product, 0.5)])

    assert len(results) == 1
    assert results[0].product_id == real_product.id


def test_parse_llm_response_malformed_json_returns_empty() -> None:
    product = make_product()
    results = parse_llm_response("this is not json at all", [(product, 0.5)])
    assert results == []


def test_parse_llm_response_clamps_out_of_range_confidence() -> None:
    product = make_product()
    raw = json.dumps([{"product_id": str(product.id), "confidence_score": 5.0, "explanation": "x"}])
    results = parse_llm_response(raw, [(product, 0.5)])
    assert results[0].confidence_score == 1.0


def _fake_openai_client(response_content: str):
    """A minimal stand-in for the OpenAI client shaped just enough to
    satisfy LlmRecommender.recommend's access pattern
    (client.chat.completions.create(...).choices[0].message.content),
    without making a real network call."""
    message = SimpleNamespace(content=response_content)
    choice = SimpleNamespace(message=message)
    response = SimpleNamespace(choices=[choice])

    class FakeCompletions:
        def create(self, **kwargs):
            return response

    class FakeChat:
        completions = FakeCompletions()

    return SimpleNamespace(chat=FakeChat())


def test_llm_recommender_end_to_end_with_fake_client() -> None:
    product = make_product()
    raw_response = json.dumps(
        [{"product_id": str(product.id), "confidence_score": 0.88, "explanation": "Matches the room."}]
    )
    fake_client = _fake_openai_client(raw_response)

    recommender = LlmRecommender(client=fake_client)
    request = RecommendationRequest(style_preference="scandinavian", top_k=5)
    results = recommender.recommend(request, [(product, 0.75)])

    assert len(results) == 1
    assert results[0].product_id == product.id
    assert results[0].confidence_score == 0.88


def test_llm_recommender_falls_back_to_retrieval_order_on_malformed_response() -> None:
    product = make_product()
    fake_client = _fake_openai_client("not valid json")

    recommender = LlmRecommender(client=fake_client)
    request = RecommendationRequest(top_k=5)
    results = recommender.recommend(request, [(product, 0.6)])

    # Falls back rather than returning nothing.
    assert len(results) == 1
    assert results[0].product_id == product.id
    assert results[0].retrieval_score == 0.6


def test_llm_recommender_returns_empty_for_no_candidates() -> None:
    fake_client = _fake_openai_client("[]")
    recommender = LlmRecommender(client=fake_client)
    request = RecommendationRequest()
    assert recommender.recommend(request, []) == []
