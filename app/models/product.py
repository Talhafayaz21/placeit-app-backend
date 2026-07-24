from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, Boolean, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.models.base import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.category import Category


class Product(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "products"

    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    brand: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    image_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    gallery_urls: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)

    price: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False)
    discount_percent: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rating: Mapped[float] = mapped_column(Numeric(3, 2), nullable=False, default=0)
    review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ar_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    colors: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)
    materials: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)
    sizes: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)

    # --- Fields the AI pipeline (placement + RAG recommendation) reads ---
    # Real-world footprint in meters, used by the placement engine to test
    # whether the product fits in detected free floor area.
    width_m: Mapped[float] = mapped_column(Numeric(5, 3), nullable=False, default=0.5)
    depth_m: Mapped[float] = mapped_column(Numeric(5, 3), nullable=False, default=0.5)
    height_m: Mapped[float] = mapped_column(Numeric(5, 3), nullable=False, default=0.5)
    # Coarse style/color tags used as RAG filter facets (e.g. "modern",
    # "scandinavian", "charcoal") — separate from the display `colors`
    # list above, which is the customer-facing variant picker.
    style_tags: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)

    category_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("categories.id"), nullable=True
    )
    category: Mapped["Category | None"] = relationship(back_populates="products")
