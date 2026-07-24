import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.cart_item import CartItem
from app.repositories.cart_repository import CartRepository
from app.repositories.product_repository import ProductRepository
from app.schemas.cart import AddToCartRequest, CartSummary
from app.schemas.cart import CartItemRead

DELIVERY_FEE = 25.0
FREE_DELIVERY_THRESHOLD = 1000.0
TAX_RATE = 0.08


class CartService:
    def __init__(self, db: Session):
        self.db = db
        self.cart = CartRepository(db)
        self.products = ProductRepository(db)

    def add_item(self, user_id: uuid.UUID, payload: AddToCartRequest) -> CartItem:
        product = self.products.get_by_id(payload.product_id)
        if product is None:
            raise NotFoundError("Product not found.")

        existing = self.cart.find_matching_line(
            user_id,
            payload.product_id,
            color=payload.selected_color,
            material=payload.selected_material,
            size=payload.selected_size,
        )
        if existing is not None:
            return self.cart.update(existing, quantity=existing.quantity + payload.quantity)

        item = CartItem(
            user_id=user_id,
            product_id=payload.product_id,
            quantity=payload.quantity,
            unit_price_snapshot=product.price,  # snapshot NOW, not looked up again later
            selected_color=payload.selected_color,
            selected_material=payload.selected_material,
            selected_size=payload.selected_size,
        )
        return self.cart.create(item)

    def update_quantity(self, user_id: uuid.UUID, item_id: uuid.UUID, quantity: int) -> CartItem:
        item = self.cart.get_by_id(item_id)
        if item is None or item.user_id != user_id:
            raise NotFoundError("Cart item not found.")
        return self.cart.update(item, quantity=quantity)

    def remove_item(self, user_id: uuid.UUID, item_id: uuid.UUID) -> None:
        item = self.cart.get_by_id(item_id)
        if item is None or item.user_id != user_id:
            raise NotFoundError("Cart item not found.")
        self.cart.delete(item)

    def get_summary(self, user_id: uuid.UUID) -> CartSummary:
        items = self.cart.get_cart_for_user(user_id)
        subtotal = sum(float(i.unit_price_snapshot) * i.quantity for i in items)
        delivery_fee = 0.0 if subtotal == 0 or subtotal >= FREE_DELIVERY_THRESHOLD else DELIVERY_FEE
        tax = round(subtotal * TAX_RATE, 2)
        total = round(subtotal + delivery_fee + tax, 2)

        return CartSummary(
            items=[CartItemRead.model_validate(i) for i in items],
            subtotal=round(subtotal, 2),
            delivery_fee=delivery_fee,
            tax=tax,
            total=total,
        )

    def clear(self, user_id: uuid.UUID) -> None:
        self.cart.clear_cart(user_id)
