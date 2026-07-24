import uuid

from pydantic import Field

from app.schemas.category import CategoryRead
from app.schemas.common import IDTimestampMixin, ORMBase


class ProductRead(ORMBase, IDTimestampMixin):
    name: str
    brand: str
    description: str
    image_url: str
    gallery_urls: list[str]
    price: float
    discount_percent: int | None
    rating: float
    review_count: int
    ar_enabled: bool
    colors: list[str]
    materials: list[str]
    sizes: list[str]
    width_m: float
    depth_m: float
    height_m: float
    style_tags: list[str]
    category: CategoryRead | None = None

    @property
    def formatted_price(self) -> str:
        return f"${self.price:,.2f}"


class ProductCreateRequest(ORMBase):
    name: str = Field(min_length=1, max_length=255)
    brand: str = Field(min_length=1, max_length=255)
    description: str = ""
    image_url: str
    gallery_urls: list[str] = Field(default_factory=list)
    price: float = Field(gt=0)
    discount_percent: int | None = Field(default=None, ge=0, le=100)
    ar_enabled: bool = False
    colors: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    sizes: list[str] = Field(default_factory=list)
    width_m: float = Field(default=0.5, gt=0)
    depth_m: float = Field(default=0.5, gt=0)
    height_m: float = Field(default=0.5, gt=0)
    style_tags: list[str] = Field(default_factory=list)
    category_id: uuid.UUID | None = None


class ProductUpdateRequest(ORMBase):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    brand: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    image_url: str | None = None
    gallery_urls: list[str] | None = None
    price: float | None = Field(default=None, gt=0)
    discount_percent: int | None = Field(default=None, ge=0, le=100)
    ar_enabled: bool | None = None
    colors: list[str] | None = None
    materials: list[str] | None = None
    sizes: list[str] | None = None
    width_m: float | None = Field(default=None, gt=0)
    depth_m: float | None = Field(default=None, gt=0)
    height_m: float | None = Field(default=None, gt=0)
    style_tags: list[str] | None = None
    category_id: uuid.UUID | None = None


class ProductFilterParams(ORMBase):
    category_id: uuid.UUID | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    ar_enabled: bool | None = None
    style_tag: str | None = None
    search: str | None = None
