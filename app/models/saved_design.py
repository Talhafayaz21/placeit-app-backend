from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.models.base import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.user import User


class SavedDesign(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "saved_designs"

    user_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    thumbnail_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    product_ids: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)

    # Structured room-understanding output (detections, room dimensions,
    # free floor area, placement transforms) from the AI pipeline that
    # produced this design, stored as JSONB so history can be replayed
    # or re-rendered without re-running YOLO/SAM2/Depth again.
    scan_result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    user: Mapped["User"] = relationship(back_populates="saved_designs")
