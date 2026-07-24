import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import ConflictError, NotFoundError
from app.models.category import Category
from app.repositories.category_repository import CategoryRepository
from app.schemas.category import CategoryCreateRequest


class CategoryService:
    def __init__(self, db: Session):
        self.db = db
        self.categories = CategoryRepository(db)

    def list_all(self) -> list[Category]:
        return self.categories.list_all_ordered()

    def get_by_id_or_raise(self, category_id: uuid.UUID) -> Category:
        category = self.categories.get_by_id(category_id)
        if category is None:
            raise NotFoundError("Category not found.")
        return category

    def create(self, payload: CategoryCreateRequest) -> Category:
        if self.categories.get_by_slug(payload.slug) is not None:
            raise ConflictError(f"Category slug '{payload.slug}' already exists.")
        category = Category(slug=payload.slug, name=payload.name, icon_name=payload.icon_name)
        return self.categories.create(category)

    def delete(self, category_id: uuid.UUID) -> None:
        category = self.get_by_id_or_raise(category_id)
        self.categories.delete(category)
