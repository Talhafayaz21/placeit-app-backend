import uuid

from sqlalchemy import or_, select
from sqlalchemy.orm import joinedload

from app.models.product import Product
from app.repositories.base_repository import BaseRepository
from app.schemas.product import ProductFilterParams


class ProductRepository(BaseRepository[Product]):
    model = Product

    def get_by_id(self, id_: uuid.UUID) -> Product | None:
        stmt = (
            select(Product)
            .options(joinedload(Product.category))
            .where(Product.id == id_)
        )
        return self.db.execute(stmt).unique().scalar_one_or_none()

    def get_by_ids(self, ids: list[uuid.UUID]) -> list[Product]:
        """Used by the RAG recommendation service to hydrate FAISS's
        returned product ids into full Product rows in one query,
        rather than N+1 individual lookups."""
        if not ids:
            return []
        stmt = select(Product).options(joinedload(Product.category)).where(Product.id.in_(ids))
        return list(self.db.execute(stmt).unique().scalars().all())

    def search(self, query: str, *, offset: int = 0, limit: int = 20) -> list[Product]:
        pattern = f"%{query}%"
        stmt = (
            select(Product)
            .options(joinedload(Product.category))
            .where(or_(Product.name.ilike(pattern), Product.brand.ilike(pattern)))
            .offset(offset)
            .limit(limit)
        )
        return list(self.db.execute(stmt).unique().scalars().all())

    def filter_products(
        self, filters: ProductFilterParams, *, offset: int = 0, limit: int = 20
    ) -> list[Product]:
        stmt = select(Product).options(joinedload(Product.category))

        if filters.category_id is not None:
            stmt = stmt.where(Product.category_id == filters.category_id)
        if filters.min_price is not None:
            stmt = stmt.where(Product.price >= filters.min_price)
        if filters.max_price is not None:
            stmt = stmt.where(Product.price <= filters.max_price)
        if filters.ar_enabled is not None:
            stmt = stmt.where(Product.ar_enabled == filters.ar_enabled)
        if filters.style_tag is not None:
            stmt = stmt.where(Product.style_tags.any(filters.style_tag))
        if filters.search:
            pattern = f"%{filters.search}%"
            stmt = stmt.where(or_(Product.name.ilike(pattern), Product.brand.ilike(pattern)))

        stmt = stmt.offset(offset).limit(limit)
        return list(self.db.execute(stmt).unique().scalars().all())

    def list_by_category(self, category_id: uuid.UUID) -> list[Product]:
        stmt = (
            select(Product)
            .options(joinedload(Product.category))
            .where(Product.category_id == category_id)
        )
        return list(self.db.execute(stmt).unique().scalars().all())

    def list_all_for_indexing(self) -> list[Product]:
        """Returns every product with no pagination — used by the RAG
        indexing job to (re)build the FAISS index from scratch. Fine at
        current catalog sizes; if the catalog grows into the tens of
        thousands, this should become a batched/streaming query instead."""
        stmt = select(Product).options(joinedload(Product.category))
        return list(self.db.execute(stmt).unique().scalars().all())
