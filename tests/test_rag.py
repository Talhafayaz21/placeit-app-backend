import uuid

import numpy as np
import pytest

from app.ai.rag.embeddings import HashingEmbedder
from app.ai.rag.faiss_index import ProductFaissIndex
from app.ai.rag.retriever import ProductRetriever, build_query_text, product_to_index_text
from app.models.category import Category
from app.models.product import Product
from app.schemas.ai.recommendation import RecommendationRequest


def make_product(**overrides) -> Product:
    defaults = dict(
        id=uuid.uuid4(),
        name="Test Product",
        brand="Test Brand",
        image_url="https://example.com/x.jpg",
        price=100.0,
        style_tags=[],
        colors=[],
        width_m=1.0,
        depth_m=1.0,
        height_m=1.0,
    )
    defaults.update(overrides)
    return Product(**defaults)


def test_hashing_embedder_is_deterministic() -> None:
    embedder = HashingEmbedder(dimension=64)
    v1 = embedder.embed(["scandinavian oak dining table"])
    v2 = embedder.embed(["scandinavian oak dining table"])
    assert np.allclose(v1, v2)


def test_hashing_embedder_similar_text_more_similar_than_different_text() -> None:
    embedder = HashingEmbedder(dimension=256)
    base = embedder.embed(["modern scandinavian oak sofa"])[0]
    similar = embedder.embed(["modern scandinavian oak couch"])[0]
    different = embedder.embed(["industrial steel bar stool"])[0]

    sim_to_similar = float(np.dot(base, similar))
    sim_to_different = float(np.dot(base, different))
    assert sim_to_similar > sim_to_different


def test_faiss_index_build_and_search_returns_closest_match() -> None:
    embedder = HashingEmbedder(dimension=128)
    index = ProductFaissIndex(dimension=128)

    ids = [uuid.uuid4() for _ in range(3)]
    texts = [
        "modern scandinavian oak sofa charcoal velvet",
        "industrial steel bar stool black metal",
        "minimalist glass coffee table",
    ]
    embeddings = embedder.embed(texts)
    index.build(ids, embeddings)

    assert index.size == 3

    query = embedder.embed(["scandinavian sofa velvet"])[0]
    results = index.search(query, top_k=3)

    assert len(results) == 3
    # The sofa (index 0) should rank first - it's the closest text match.
    assert results[0][0] == ids[0]


def test_faiss_index_save_and_load_roundtrip(tmp_path) -> None:
    embedder = HashingEmbedder(dimension=64)
    index = ProductFaissIndex(dimension=64)
    ids = [uuid.uuid4() for _ in range(2)]
    embeddings = embedder.embed(["red sofa", "blue chair"])
    index.build(ids, embeddings)

    save_path = tmp_path / "test_index.faiss"
    index.save(save_path)

    loaded = ProductFaissIndex.load(save_path)
    assert loaded.size == 2

    query = embedder.embed(["red sofa"])[0]
    results = loaded.search(query, top_k=1)
    assert results[0][0] == ids[0]


def test_faiss_index_rejects_mismatched_dimension() -> None:
    index = ProductFaissIndex(dimension=64)
    with pytest.raises(ValueError):
        index.build([uuid.uuid4()], np.zeros((1, 32), dtype=np.float32))


def test_build_query_text_includes_style_and_budget_hints() -> None:
    request = RecommendationRequest(
        style_preference="scandinavian",
        dominant_colors=["charcoal", "oak"],
        free_floor_area_m2=3.0,
    )
    query = build_query_text(request)
    assert "scandinavian" in query
    assert "charcoal" in query
    assert "compact" in query


def test_product_to_index_text_includes_category() -> None:
    category = Category(id=uuid.uuid4(), slug="living-room", name="Living Room", icon_name="chair")
    product = make_product(name="Oslo Sofa", brand="Nordic Home", style_tags=["scandinavian"])
    product.category = category
    text = product_to_index_text(product)
    assert "Oslo Sofa" in text
    assert "Nordic Home" in text
    assert "Living Room" in text
    assert "scandinavian" in text


def test_retriever_end_to_end_with_budget_filter() -> None:
    embedder = HashingEmbedder(dimension=128)
    index = ProductFaissIndex(dimension=128)
    retriever = ProductRetriever(index, embedder)

    cheap_sofa = make_product(name="Budget Sofa", style_tags=["scandinavian"], colors=["charcoal"], price=400.0)
    expensive_sofa = make_product(
        name="Luxury Scandinavian Sofa", style_tags=["scandinavian"], colors=["charcoal"], price=5000.0
    )
    unrelated = make_product(name="Industrial Bar Stool", style_tags=["industrial"], colors=["black"], price=150.0)

    products = [cheap_sofa, expensive_sofa, unrelated]
    retriever.build_index_from_products(products)

    request = RecommendationRequest(
        style_preference="scandinavian", dominant_colors=["charcoal"], budget_max=1000.0, top_k=5
    )
    results = retriever.retrieve(
        request, products_by_id={p.id: p for p in products}, top_k=5
    )

    result_names = [p.name for p, _ in results]
    assert "Budget Sofa" in result_names
    assert "Luxury Scandinavian Sofa" not in result_names  # filtered out by budget_max


def test_retriever_handles_empty_catalog_gracefully() -> None:
    embedder = HashingEmbedder(dimension=64)
    index = ProductFaissIndex(dimension=64)
    retriever = ProductRetriever(index, embedder)

    request = RecommendationRequest(style_preference="modern")
    results = retriever.retrieve(request, products_by_id={}, top_k=5)
    assert results == []
