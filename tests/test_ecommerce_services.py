import uuid

import pytest
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.middleware.error_handler import NotFoundError, ValidationAppError
from app.models.category import Category
from app.models.notification import NotificationType
from app.models.product import Product
from app.models.user import User
from app.repositories.category_repository import CategoryRepository
from app.repositories.product_repository import ProductRepository
from app.repositories.user_repository import UserRepository
from app.schemas.cart import AddToCartRequest
from app.schemas.order import CheckoutRequest
from app.schemas.saved_design import SavedDesignCreateRequest
from app.services.cart_service import CartService
from app.services.notification_service import NotificationService
from app.services.order_service import OrderService
from app.services.saved_design_service import SavedDesignService
from app.services.wishlist_service import WishlistService


@pytest.fixture
def db() -> Session:
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()


@pytest.fixture
def user(db: Session) -> User:
    u = User(email=f"svc-test-{uuid.uuid4()}@example.com", hashed_password="x", full_name="Test User")
    return UserRepository(db).create(u)


@pytest.fixture
def cheap_product(db: Session) -> Product:
    p = Product(name="Cheap Lamp", brand="Test", image_url="https://example.com/lamp.jpg", price=50.00)
    return ProductRepository(db).create(p)


@pytest.fixture
def expensive_product(db: Session) -> Product:
    p = Product(name="Expensive Sofa", brand="Test", image_url="https://example.com/sofa.jpg", price=1500.00)
    return ProductRepository(db).create(p)


def test_cart_add_consolidates_matching_lines(db: Session, user: User, cheap_product: Product) -> None:
    service = CartService(db)
    service.add_item(user.id, AddToCartRequest(product_id=cheap_product.id, quantity=1))
    service.add_item(user.id, AddToCartRequest(product_id=cheap_product.id, quantity=2))

    summary = service.get_summary(user.id)
    assert len(summary.items) == 1
    assert summary.items[0].quantity == 3


def test_cart_delivery_fee_waived_above_threshold(
    db: Session, user: User, cheap_product: Product, expensive_product: Product
) -> None:
    service = CartService(db)
    service.add_item(user.id, AddToCartRequest(product_id=cheap_product.id, quantity=1))
    summary = service.get_summary(user.id)
    assert summary.delivery_fee == 25.0  # below $1000 threshold

    service.add_item(user.id, AddToCartRequest(product_id=expensive_product.id, quantity=1))
    summary = service.get_summary(user.id)
    assert summary.subtotal == 1550.0
    assert summary.delivery_fee == 0.0  # now above threshold
    assert summary.tax == round(1550.0 * 0.08, 2)
    assert summary.total == round(1550.0 + 0 + summary.tax, 2)


def test_checkout_fails_on_empty_cart(db: Session, user: User) -> None:
    service = OrderService(db)
    with pytest.raises(ValidationAppError):
        service.checkout(user.id, CheckoutRequest(shipping_address="1 Main St", payment_method_label="Visa"))


def test_checkout_recomputes_totals_and_clears_cart(
    db: Session, user: User, cheap_product: Product
) -> None:
    cart_service = CartService(db)
    order_service = OrderService(db)

    cart_service.add_item(user.id, AddToCartRequest(product_id=cheap_product.id, quantity=4))

    order = order_service.checkout(
        user.id, CheckoutRequest(shipping_address="221B Baker Street", payment_method_label="Visa")
    )

    assert order.subtotal == 200.0  # 50 * 4, server-computed
    assert order.delivery_fee == 25.0
    assert order.tax == round(200.0 * 0.08, 2)
    assert len(order.items) == 1
    assert order.items[0].quantity == 4
    assert order.items[0].product_name_snapshot == "Cheap Lamp"

    # Cart must be empty after checkout.
    summary = cart_service.get_summary(user.id)
    assert len(summary.items) == 0

    # Order shows up in the user's history.
    orders = order_service.list_for_user(user.id)
    assert len(orders) == 1
    assert orders[0].id == order.id


def test_checkout_snapshot_survives_later_price_change(
    db: Session, user: User, cheap_product: Product
) -> None:
    cart_service = CartService(db)
    order_service = OrderService(db)

    cart_service.add_item(user.id, AddToCartRequest(product_id=cheap_product.id, quantity=1))
    order = order_service.checkout(
        user.id, CheckoutRequest(shipping_address="1 Main St", payment_method_label="Visa")
    )
    original_total = order.total

    # Product price changes after the order was placed.
    ProductRepository(db).update(cheap_product, price=999999.00)

    fetched = order_service.get_by_id_or_raise(order.id, user.id)
    assert fetched.total == original_total  # unaffected by the later price change


def test_wishlist_toggle(db: Session, user: User, cheap_product: Product) -> None:
    service = WishlistService(db)

    now_wishlisted = service.toggle(user.id, cheap_product.id)
    assert now_wishlisted is True
    assert len(service.list_for_user(user.id)) == 1

    now_wishlisted = service.toggle(user.id, cheap_product.id)
    assert now_wishlisted is False
    assert len(service.list_for_user(user.id)) == 0


def test_saved_design_create_and_delete_ownership_check(db: Session, user: User) -> None:
    service = SavedDesignService(db)
    other_user = UserRepository(db).create(
        User(email=f"other-{uuid.uuid4()}@example.com", hashed_password="x", full_name="Other")
    )

    design = service.create(
        user.id,
        SavedDesignCreateRequest(name="Living Room v1", thumbnail_url="https://example.com/thumb.png"),
    )
    assert len(service.list_for_user(user.id)) == 1

    # Another user cannot delete someone else's design.
    with pytest.raises(NotFoundError):
        service.delete(other_user.id, design.id)

    service.delete(user.id, design.id)
    assert len(service.list_for_user(user.id)) == 0


def test_notification_service_lifecycle(db: Session, user: User) -> None:
    service = NotificationService(db)
    service.create(user.id, title="Order shipped", body="On its way", type=NotificationType.ORDER)
    service.create(user.id, title="Sale", body="40% off", type=NotificationType.PROMO)

    assert service.unread_count(user.id) == 2

    notifications = service.list_for_user(user.id)
    service.mark_read(user.id, notifications[0].id)
    assert service.unread_count(user.id) == 1

    service.mark_all_read(user.id)
    assert service.unread_count(user.id) == 0
