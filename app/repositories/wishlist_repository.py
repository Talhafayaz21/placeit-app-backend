import uuid

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.models.wishlist_item import WishlistItem
from app.repositories.base_repository import BaseRepository


class WishlistRepository(BaseRepository[WishlistItem]):
    model = WishlistItem

    def list_for_user(self, user_id: uuid.UUID) -> list[WishlistItem]:
        stmt = (
            select(WishlistItem)
            .options(joinedload(WishlistItem.product))
            .where(WishlistItem.user_id == user_id)
            .order_by(WishlistItem.created_at.desc())
        )
        return list(self.db.execute(stmt).unique().scalars().all())

    def find(self, user_id: uuid.UUID, product_id: uuid.UUID) -> WishlistItem | None:
        stmt = select(WishlistItem).where(
            WishlistItem.user_id == user_id, WishlistItem.product_id == product_id
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def count_for_user(self, user_id: uuid.UUID) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(WishlistItem).where(WishlistItem.user_id == user_id)
        return self.db.execute(stmt).scalar_one()
