import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.product import Product
from app.repositories.product_repository import ProductRepository
from app.schemas.product import ProductCreateRequest, ProductFilterParams, ProductUpdateRequest


class ProductService:
    def __init__(self, db: Session):
        self.db = db
        self.products = ProductRepository(db)

    def get_by_id_or_raise(self, product_id: uuid.UUID) -> Product:
        product = self.products.get_by_id(product_id)
        if product is None:
            raise NotFoundError("Product not found.")
        return product

    def list_products(self, *, page: int = 1, page_size: int = 20) -> tuple[list[Product], int]:
        offset = (page - 1) * page_size
        items = self.products.list_all(offset=offset, limit=page_size)
        total = self.products.count_all()
        return items, total

    def search(self, query: str, *, page: int = 1, page_size: int = 20) -> list[Product]:
        offset = (page - 1) * page_size
        return self.products.search(query, offset=offset, limit=page_size)

    def filter_products(
        self, filters: ProductFilterParams, *, page: int = 1, page_size: int = 20
    ) -> list[Product]:
        offset = (page - 1) * page_size
        return self.products.filter_products(filters, offset=offset, limit=page_size)

    def list_by_category(self, category_id: uuid.UUID) -> list[Product]:
        return self.products.list_by_category(category_id)

    def create(self, payload: ProductCreateRequest) -> Product:
        product = Product(**payload.model_dump())
        return self.products.create(product)

    def update(self, product_id: uuid.UUID, payload: ProductUpdateRequest) -> Product:
        product = self.get_by_id_or_raise(product_id)
        updates = payload.model_dump(exclude_unset=True)
        return self.products.update(product, **updates) if updates else product

    def delete(self, product_id: uuid.UUID) -> None:
        product = self.get_by_id_or_raise(product_id)
        self.products.delete(product)
