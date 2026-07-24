import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError, ValidationAppError
from app.models.order import Order, OrderItem
from app.repositories.cart_repository import CartRepository
from app.repositories.order_repository import OrderRepository
from app.schemas.order import CheckoutRequest
from app.services.cart_service import DELIVERY_FEE, FREE_DELIVERY_THRESHOLD, TAX_RATE


class OrderService:
    def __init__(self, db: Session):
        self.db = db
        self.orders = OrderRepository(db)
        self.cart = CartRepository(db)

    def checkout(self, user_id: uuid.UUID, payload: CheckoutRequest) -> Order:
        cart_items = self.cart.get_cart_for_user(user_id)
        if not cart_items:
            raise ValidationAppError("Your cart is empty.", code="empty_cart")

        # Recompute every figure from the cart's snapshotted unit prices —
        # never from anything the client sent.
        subtotal = sum(float(i.unit_price_snapshot) * i.quantity for i in cart_items)
        delivery_fee = 0.0 if subtotal >= FREE_DELIVERY_THRESHOLD else DELIVERY_FEE
        tax = round(subtotal * TAX_RATE, 2)
        total = round(subtotal + delivery_fee + tax, 2)

        order = Order(
            user_id=user_id,
            subtotal=round(subtotal, 2),
            delivery_fee=delivery_fee,
            tax=tax,
            total=total,
            shipping_address=payload.shipping_address,
        )
        order.items = [
            OrderItem(
                product_id=item.product_id,
                product_name_snapshot=item.product.name,
                unit_price_snapshot=item.unit_price_snapshot,
                quantity=item.quantity,
                selected_color=item.selected_color,
                selected_material=item.selected_material,
                selected_size=item.selected_size,
            )
            for item in cart_items
        ]

        # Single transaction: persist the order + items, then empty the
        # cart, and commit once. If anything raises before commit, the
        # whole thing rolls back — we never end up with an order placed
        # but the cart not cleared, or vice versa.
        self.db.add(order)
        for item in cart_items:
            self.db.delete(item)
        self.db.commit()
        self.db.refresh(order)
        return order

    def get_by_id_or_raise(self, order_id: uuid.UUID, user_id: uuid.UUID) -> Order:
        order = self.orders.get_by_id(order_id)
        if order is None or order.user_id != user_id:
            raise NotFoundError("Order not found.")
        return order

    def list_for_user(self, user_id: uuid.UUID) -> list[Order]:
        return self.orders.list_for_user(user_id)
