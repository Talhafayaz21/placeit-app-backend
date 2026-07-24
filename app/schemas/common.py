import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ORMBase(BaseModel):
    """Base for schemas that read directly from SQLAlchemy model instances
    via .model_validate(orm_obj) — from_attributes lets Pydantic pull
    fields off attributes rather than requiring a dict.
    """

    model_config = ConfigDict(from_attributes=True)


class IDTimestampMixin(BaseModel):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime


class PaginationParams(BaseModel):
    page: int = 1
    page_size: int = 20

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


class PaginatedResponse[T](BaseModel):
    items: list[T]
    total: int
    page: int
    page_size: int

    @property
    def has_more(self) -> bool:
        return self.page * self.page_size < self.total
