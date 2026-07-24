import uuid

import pytest
from sqlalchemy.orm import Session

from app.core.database import SessionLocal, engine, Base
from app.models.category import Category
from app.models.product import Product
from app.models.user import User
from app.repositories.cart_repository import CartRepository
from app.repositories.category_repository import CategoryRepository
from app.repositories.notification_repository import NotificationRepository
from app.repositories.product_repository import ProductRepository
from app.repositories.user_repository import UserRepository
from app.repositories.wishlist_repository import WishlistRepository
from app.models.cart_item import CartItem
from app.models.wishlist_item import WishlistItem
from app.models.notification import Notification, NotificationType


@pytest.fixture
def db() -> Session:
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()


@pytest.fixture
def user(db: Session) -> User:
    repo = UserRepository(db)
    u = User(email=f"test-{uuid.uuid4()}@example.com", hashed_password="x", full_name="Test User")
    return repo.create(u)


@pytest.fixture
def category(db: Session) -> Category:
    repo = CategoryRepository(db)
    c = Category(slug=f"cat-{uuid.uuid4().hex[:8]}", name="Test Category", icon_name="chair")
    return repo.create(c)


@pytest.fixture
def product(db: Session, category: Category) -> Product:
    repo = ProductRepository(db)
    p = Product(
        name="Test Sofa",
        brand="Test Brand",
        image_url="https://example.com/sofa.jpg",
        price=999.99,
        category_id=category.id,
        width_m=2.1,
        depth_m=0.9,
        height_m=0.85,
    )
    return repo.create(p)


def test_user_repository_get_by_email(db: Session, user: User) -> None:
    repo = UserRepository(db)
    found = repo.get_by_email(user.email)
    assert found is not None
    assert found.id == user.id
    assert repo.email_exists(user.email) is True
    assert repo.email_exists("nonexistent@example.com") is False


def test_product_repository_search(db: Session, product: Product) -> None:
    repo = ProductRepository(db)
    results = repo.search("Test Sofa")
    assert any(p.id == product.id for p in results)

    results = repo.search("NoMatchXYZ123")
    assert len(results) == 0


def test_product_repository_get_by_ids_preserves_existing(db: Session, product: Product) -> None:
    repo = ProductRepository(db)
    fake_id = uuid.uuid4()
    results = repo.get_by_ids([product.id, fake_id])
    assert len(results) == 1
    assert results[0].id == product.id


def test_cart_repository_find_matching_line(db: Session, user: User, product: Product) -> None:
    cart_repo = CartRepository(db)
    item = CartItem(
        user_id=user.id,
        product_id=product.id,
        quantity=2,
        unit_price_snapshot=product.price,
        selected_color="Charcoal",
    )
    cart_repo.create(item)

    found = cart_repo.find_matching_line(
        user.id, product.id, color="Charcoal", material=None, size=None
    )
    assert found is not None
    assert found.quantity == 2

    not_found = cart_repo.find_matching_line(
        user.id, product.id, color="Ivory", material=None, size=None
    )
    assert not_found is None

    cart_items = cart_repo.get_cart_for_user(user.id)
    assert len(cart_items) == 1
    assert cart_items[0].line_total == 2 * float(product.price)


def test_wishlist_repository_roundtrip(db: Session, user: User, product: Product) -> None:
    repo = WishlistRepository(db)
    assert repo.find(user.id, product.id) is None

    repo.create(WishlistItem(user_id=user.id, product_id=product.id))

    found = repo.find(user.id, product.id)
    assert found is not None
    assert repo.count_for_user(user.id) == 1

    items = repo.list_for_user(user.id)
    assert items[0].product.id == product.id


def test_notification_repository_mark_all_read(db: Session, user: User) -> None:
    repo = NotificationRepository(db)
    repo.create(Notification(user_id=user.id, title="Hi", body="Body", type=NotificationType.SYSTEM))
    repo.create(Notification(user_id=user.id, title="Hi 2", body="Body 2", type=NotificationType.PROMO))

    assert repo.count_unread(user.id) == 2
    repo.mark_all_read(user.id)
    assert repo.count_unread(user.id) == 0
