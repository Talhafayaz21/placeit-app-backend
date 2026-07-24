from sqlalchemy import select

from app.models.category import Category
from app.repositories.base_repository import BaseRepository


class CategoryRepository(BaseRepository[Category]):
    model = Category

    def get_by_slug(self, slug: str) -> Category | None:
        stmt = select(Category).where(Category.slug == slug)
        return self.db.execute(stmt).scalar_one_or_none()

    def list_all_ordered(self) -> list[Category]:
        stmt = select(Category).order_by(Category.name)
        return list(self.db.execute(stmt).scalars().all())
