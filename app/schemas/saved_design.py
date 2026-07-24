from typing import Any

from pydantic import Field

from app.schemas.common import IDTimestampMixin, ORMBase


class SavedDesignRead(ORMBase, IDTimestampMixin):
    name: str
    thumbnail_url: str
    product_ids: list[str]
    scan_result: dict[str, Any] | None = None


class SavedDesignCreateRequest(ORMBase):
    name: str = Field(min_length=1, max_length=255)
    thumbnail_url: str
    product_ids: list[str] = Field(default_factory=list)
    scan_result: dict[str, Any] | None = None
