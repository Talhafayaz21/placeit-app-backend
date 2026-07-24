from sqlalchemy.orm import Session

from app.ai.rag.embeddings import EmbeddingProvider, get_embedder
from app.ai.rag.faiss_index import ProductFaissIndex
from app.ai.rag.retriever import ProductRetriever
from app.ai.recommendation.llm_recommender import LlmRecommender
from app.repositories.product_repository import ProductRepository
from app.schemas.ai.recommendation import RecommendationRequest, RecommendationResponse


class _SharedRecommendationState:
    """Holds everything expensive to build (the embedder, the FAISS
    index, the LLM client) at module/process scope, decoupled from any
    single request's DB session. RecommendationService instances are
    cheap and request-scoped (like every other *Service class in this
    app); this class is the one thing that ISN'T request-scoped, since
    rebuilding embeddings for the whole catalog on every request would
    be far too slow.
    """

    def __init__(self) -> None:
        self.embedder: EmbeddingProvider = get_embedder()
        self.index = ProductFaissIndex(dimension=self.embedder.dimension)
        self.retriever = ProductRetriever(self.index, self.embedder)
        self.llm = LlmRecommender()
        self.index_built = False


_shared_state: _SharedRecommendationState | None = None


def _get_shared_state() -> _SharedRecommendationState:
    global _shared_state
    if _shared_state is None:
        _shared_state = _SharedRecommendationState()
    return _shared_state


class RecommendationService:
    """Ties RAG retrieval (FAISS similarity search over the product
    catalog) and LLM re-ranking/explanation together into the
    /ai/recommend endpoint. Cheap to construct per-request - the
    expensive embedder/index/LLM client live in _SharedRecommendationState
    instead, one per process.

    Call rebuild_index() after products are added/changed - this
    service does not auto-detect catalog changes.
    """

    def __init__(self, db: Session):
        self.db = db
        self.products = ProductRepository(db)
        self._shared = _get_shared_state()

    def rebuild_index(self) -> None:
        products = self.products.list_all_for_indexing()
        self._shared.retriever.build_index_from_products(products)
        self._shared.index_built = True

    def recommend(self, request: RecommendationRequest) -> RecommendationResponse:
        if not self._shared.index_built:
            self.rebuild_index()

        all_products = self.products.list_all_for_indexing()
        products_by_id = {p.id: p for p in all_products}

        candidates = self._shared.retriever.retrieve(
            request, products_by_id=products_by_id, top_k=request.top_k
        )
        recommendations = self._shared.llm.recommend(request, candidates)

        return RecommendationResponse(
            recommendations=recommendations,
            query_summary=(
                f"Matched against {len(all_products)} products using style="
                f"{request.style_preference or 'any'}, budget_max={request.budget_max or 'none'}."
            ),
        )
