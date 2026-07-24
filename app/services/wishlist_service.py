import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.wishlist_item import WishlistItem
from app.repositories.product_repository import ProductRepository
from app.repositories.wishlist_repository import WishlistRepository


class WishlistService:
    def __init__(self, db: Session):
        self.db = db
        self.wishlist = WishlistRepository(db)
        self.products = ProductRepository(db)

    def list_for_user(self, user_id: uuid.UUID) -> list[WishlistItem]:
        return self.wishlist.list_for_user(user_id)

    def add(self, user_id: uuid.UUID, product_id: uuid.UUID) -> WishlistItem:
        if self.products.get_by_id(product_id) is None:
            raise NotFoundError("Product not found.")

        existing = self.wishlist.find(user_id, product_id)
        if existing is not None:
            return existing  # idempotent - adding twice is a no-op, not an error

        return self.wishlist.create(WishlistItem(user_id=user_id, product_id=product_id))

    def remove(self, user_id: uuid.UUID, product_id: uuid.UUID) -> None:
        existing = self.wishlist.find(user_id, product_id)
        if existing is not None:
            self.wishlist.delete(existing)

    def toggle(self, user_id: uuid.UUID, product_id: uuid.UUID) -> bool:
        """Returns the new state: True if now wishlisted, False if removed."""
        existing = self.wishlist.find(user_id, product_id)
        if existing is not None:
            self.wishlist.delete(existing)
            return False
        self.add(user_id, product_id)
        return True
