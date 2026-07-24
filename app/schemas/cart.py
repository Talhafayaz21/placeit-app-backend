import uuid

from pydantic import Field

from app.schemas.common import IDTimestampMixin, ORMBase
from app.schemas.product import ProductRead


class CartItemRead(ORMBase, IDTimestampMixin):
    product: ProductRead
    quantity: int
    unit_price_snapshot: float
    selected_color: str | None
    selected_material: str | None
    selected_size: str | None

    @property
    def line_total(self) -> float:
        return self.unit_price_snapshot * self.quantity


class AddToCartRequest(ORMBase):
    product_id: uuid.UUID
    quantity: int = Field(default=1, ge=1)
    selected_color: str | None = None
    selected_material: str | None = None
    selected_size: str | None = None


class UpdateCartItemRequest(ORMBase):
    quantity: int = Field(ge=1)


class CartSummary(ORMBase):
    items: list[CartItemRead]
    subtotal: float
    delivery_fee: float
    tax: float
    total: float
