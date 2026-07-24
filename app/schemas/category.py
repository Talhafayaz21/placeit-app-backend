from pydantic import Field

from app.schemas.common import IDTimestampMixin, ORMBase


class CategoryRead(ORMBase, IDTimestampMixin):
    slug: str
    name: str
    icon_name: str


class CategoryCreateRequest(ORMBase):
    slug: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    icon_name: str = Field(default="chair", max_length=64)
