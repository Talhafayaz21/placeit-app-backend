from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Returns an (N, D) float32 array of L2-normalized embeddings,
        one row per input text, so downstream cosine similarity can be
        computed as a plain dot product."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Production embedder: a real sentence-transformers model. This is
    correct integration code, but UNVERIFIED in this environment — it
    needs network access to HuggingFace Hub to download model weights
    on first use, and this sandbox can't reach huggingface.co. Test on
    your GPU machine before relying on it.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # heavy import - deferred

        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self._dimension


class HashingEmbedder(EmbeddingProvider):
    """Dependency-free deterministic embedder: hashes character n-grams
    into a fixed-size vector (the "hashing trick", same idea sklearn's
    HashingVectorizer uses), then L2-normalizes.

    This is NOT a semantic embedder - it has no notion of "sofa" and
    "couch" meaning similar things. It exists so faiss_index.py and
    retriever.py have a real, working, zero-ML-dependency embedder to
    be tested against (see tests/test_rag.py), and as an offline
    fallback if SentenceTransformerEmbedder's model can't be loaded
    (no network, no GPU). Swap in SentenceTransformerEmbedder (or an
    OpenAI embeddings call) for actual semantic retrieval quality.
    """

    def __init__(self, dimension: int = 256, n_gram_size: int = 3):
        self._dimension = dimension
        self._n_gram_size = n_gram_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            normalized = text.lower().strip()
            for start in range(max(1, len(normalized) - self._n_gram_size + 1)):
                gram = normalized[start : start + self._n_gram_size]
                bucket = hash(gram) % self._dimension
                vectors[i, bucket] += 1.0

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    @property
    def dimension(self) -> int:
        return self._dimension


def get_embedder(*, use_semantic: bool = True) -> EmbeddingProvider:
    """Factory used by the rest of the app. Falls back to the hashing
    embedder if the semantic model can't be loaded (missing
    sentence-transformers, no network), so the recommendation feature
    degrades to weaker-but-functional keyword-ish matching rather than
    crashing outright.
    """
    if use_semantic:
        try:
            return SentenceTransformerEmbedder()
        except Exception:  # noqa: BLE001 - deliberately broad: any load failure -> fallback
            pass
    return HashingEmbedder()
