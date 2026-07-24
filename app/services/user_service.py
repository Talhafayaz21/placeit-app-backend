import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.user import User
from app.repositories.order_repository import OrderRepository
from app.repositories.saved_design_repository import SavedDesignRepository
from app.repositories.user_repository import UserRepository
from app.repositories.wishlist_repository import WishlistRepository
from app.schemas.user import UserProfileStats


class UserService:
    def __init__(self, db: Session):
        self.db = db
        self.users = UserRepository(db)
        self.orders = OrderRepository(db)
        self.wishlist = WishlistRepository(db)
        self.saved_designs = SavedDesignRepository(db)

    def get_by_id_or_raise(self, user_id: uuid.UUID) -> User:
        user = self.users.get_by_id(user_id)
        if user is None:
            raise NotFoundError("User not found.")
        return user

    def update_profile(self, user_id: uuid.UUID, *, full_name: str | None) -> User:
        user = self.get_by_id_or_raise(user_id)
        fields = {}
        if full_name is not None:
            fields["full_name"] = full_name
        return self.users.update(user, **fields) if fields else user

    def get_profile_stats(self, user_id: uuid.UUID) -> UserProfileStats:
        # Computed live from each domain's own table rather than stored
        # counters on User, so these numbers can never drift out of sync
        # with the actual orders/wishlist/designs.
        return UserProfileStats(
            order_count=self.orders.count_for_user(user_id),
            wishlist_count=self.wishlist.count_for_user(user_id),
            saved_design_count=self.saved_designs.count_for_user(user_id),
        )
