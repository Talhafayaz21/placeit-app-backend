import uuid

from pydantic import Field

from app.models.order import OrderStatus
from app.schemas.common import IDTimestampMixin, ORMBase


class OrderItemRead(ORMBase, IDTimestampMixin):
    product_id: uuid.UUID
    product_name_snapshot: str
    unit_price_snapshot: float
    quantity: int
    selected_color: str | None
    selected_material: str | None
    selected_size: str | None

    @property
    def line_total(self) -> float:
        return self.unit_price_snapshot * self.quantity


class OrderRead(ORMBase, IDTimestampMixin):
    status: OrderStatus
    subtotal: float
    delivery_fee: float
    tax: float
    total: float
    shipping_address: str
    items: list[OrderItemRead]


class CheckoutRequest(ORMBase):
    shipping_address: str = Field(min_length=1, max_length=1024)
    payment_method_label: str = Field(min_length=1, max_length=128)
