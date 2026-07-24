import pickle
import uuid
from pathlib import Path

import faiss
import numpy as np


class ProductFaissIndex:
    """Wraps a FAISS flat inner-product index (cosine similarity, since
    embeddings are pre-normalized) over product embeddings, with a
    parallel id list mapping FAISS's internal integer positions back to
    real product UUIDs.

    Flat (exact, brute-force) search is intentional at expected catalog
    sizes (thousands, not millions, of SKUs) - it's exact and needs no
    training step, unlike IVF/HNSW indexes. Swap to
    faiss.IndexIVFFlat or IndexHNSWFlat if the catalog grows past
    roughly 100k products and search latency becomes a problem.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._product_ids: list[uuid.UUID] = []

    @property
    def size(self) -> int:
        return len(self._product_ids)

    def build(self, product_ids: list[uuid.UUID], embeddings: np.ndarray) -> None:
        if embeddings.shape[0] != len(product_ids):
            raise ValueError("embeddings and product_ids must have the same length")
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.dimension}"
            )

        self._index = faiss.IndexFlatIP(self.dimension)
        self._index.add(embeddings.astype(np.float32))
        self._product_ids = list(product_ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[uuid.UUID, float]]:
        if self.size == 0:
            return []

        query = query_embedding.astype(np.float32).reshape(1, -1)
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx == -1:
                continue
            results.append((self._product_ids[idx], float(score)))
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))
        with open(path.with_suffix(".ids.pkl"), "wb") as f:
            pickle.dump(self._product_ids, f)

    @classmethod
    def load(cls, path: str | Path) -> "ProductFaissIndex":
        path = Path(path)
        index = faiss.read_index(str(path))
        with open(path.with_suffix(".ids.pkl"), "rb") as f:
            product_ids = pickle.load(f)

        instance = cls(dimension=index.d)
        instance._index = index
        instance._product_ids = product_ids
        return instance
