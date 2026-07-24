"""Importing this package registers every model with Base.metadata and
lets SQLAlchemy resolve the string-based relationship() references each
model file uses (e.g. Mapped["CartItem"]) via configure_mappers().

Alembic's env.py imports this package (not individual model modules) so
autogenerate always sees the complete schema.
"""

from app.models.cart_item import CartItem
from app.models.category import Category
from app.models.notification import Notification, NotificationType
from app.models.order import Order, OrderItem, OrderStatus
from app.models.product import Product
from app.models.saved_design import SavedDesign
from app.models.user import User
from app.models.wishlist_item import WishlistItem

__all__ = [
    "User",
    "Product",
    "Category",
    "CartItem",
    "Order",
    "OrderItem",
    "OrderStatus",
    "WishlistItem",
    "SavedDesign",
    "Notification",
    "NotificationType",
]
