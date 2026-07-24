import uuid

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.models.cart_item import CartItem
from app.repositories.base_repository import BaseRepository


class CartRepository(BaseRepository[CartItem]):
    model = CartItem

    def get_cart_for_user(self, user_id: uuid.UUID) -> list[CartItem]:
        stmt = (
            select(CartItem)
            .options(joinedload(CartItem.product))
            .where(CartItem.user_id == user_id)
            .order_by(CartItem.created_at)
        )
        return list(self.db.execute(stmt).unique().scalars().all())

    def find_matching_line(
        self,
        user_id: uuid.UUID,
        product_id: uuid.UUID,
        *,
        color: str | None,
        material: str | None,
        size: str | None,
    ) -> CartItem | None:
        """A 'line' is unique per (user, product, variant combo) - adding
        the same product+variant again should increment quantity, not
        create a second row."""
        stmt = select(CartItem).where(
            CartItem.user_id == user_id,
            CartItem.product_id == product_id,
            CartItem.selected_color == color,
            CartItem.selected_material == material,
            CartItem.selected_size == size,
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def clear_cart(self, user_id: uuid.UUID) -> None:
        for item in self.get_cart_for_user(user_id):
            self.db.delete(item)
        self.db.commit()
