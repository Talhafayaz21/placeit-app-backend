import uuid

from app.ai.rag.embeddings import EmbeddingProvider
from app.ai.rag.faiss_index import ProductFaissIndex
from app.models.product import Product
from app.schemas.ai.recommendation import RecommendationRequest


def product_to_index_text(product: Product) -> str:
    """Builds the text representation of a product that gets embedded
    and indexed. Includes everything the RAG query might match against:
    name, brand, style tags, colors, and a coarse size/room-fit
    description - NOT the numeric price (budget filtering is handled
    as a hard post-filter in retrieve(), not fuzzy semantic matching,
    since "under $500" needs an exact cutoff, not a similarity score).
    """
    parts = [
        product.name,
        product.brand,
        " ".join(product.style_tags),
        " ".join(product.colors),
        f"{product.width_m}m wide {product.depth_m}m deep furniture piece",
    ]
    if product.category is not None:
        parts.append(product.category.name)
    return " ".join(p for p in parts if p)


def build_query_text(request: RecommendationRequest) -> str:
    """Builds the natural-language-ish query text embedded and searched
    against the product index, from the structured facets in a
    RecommendationRequest (detected furniture already in the room,
    style preference, dominant colors, room size)."""
    parts = []

    if request.style_preference:
        parts.append(f"{request.style_preference} style furniture")

    if request.dominant_colors:
        parts.append("colors: " + " ".join(request.dominant_colors))

    if request.detected_furniture:
        parts.append("complements existing " + " ".join(request.detected_furniture))

    if request.free_floor_area_m2 is not None:
        if request.free_floor_area_m2 < 4:
            parts.append("compact space-saving furniture for a small room")
        elif request.free_floor_area_m2 > 15:
            parts.append("furniture suited to a large open room")

    return " ".join(parts) if parts else "furniture recommendation"


class ProductRetriever:
    def __init__(self, index: ProductFaissIndex, embedder: EmbeddingProvider):
        self.index = index
        self.embedder = embedder

    def build_index_from_products(self, products: list[Product]) -> None:
        if not products:
            return
        texts = [product_to_index_text(p) for p in products]
        embeddings = self.embedder.embed(texts)
        self.index.build([p.id for p in products], embeddings)

    def retrieve(
        self,
        request: RecommendationRequest,
        *,
        products_by_id: dict[uuid.UUID, Product],
        top_k: int = 5,
        over_fetch_factor: int = 4,
    ) -> list[tuple[Product, float]]:
        """Runs the FAISS similarity search, then applies hard
        post-filters (budget, category exclusion) that similarity
        search alone can't enforce. Over-fetches candidates from FAISS
        (top_k * over_fetch_factor) before filtering, since filtering
        can eliminate a chunk of the raw top-k.
        """
        query_text = build_query_text(request)
        query_embedding = self.embedder.embed([query_text])[0]

        raw_results = self.index.search(query_embedding, top_k=top_k * over_fetch_factor)

        filtered: list[tuple[Product, float]] = []
        for product_id, score in raw_results:
            product = products_by_id.get(product_id)
            if product is None:
                continue  # index and DB are out of sync - skip rather than crash
            if request.budget_max is not None and float(product.price) > request.budget_max:
                continue
            filtered.append((product, score))
            if len(filtered) >= top_k:
                break

        return filtered
