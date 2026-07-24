from pydantic import EmailStr, Field

from app.schemas.common import IDTimestampMixin, ORMBase


class UserRead(ORMBase, IDTimestampMixin):
    email: EmailStr
    full_name: str
    is_gold_member: bool


class UserUpdateRequest(ORMBase):
    full_name: str | None = Field(default=None, min_length=1, max_length=255)


class UserProfileStats(ORMBase):
    """Aggregated counts shown on the Profile screen header card -
    computed by the service layer via joins, never stored as columns
    that could drift out of sync with reality."""

    order_count: int
    wishlist_count: int
    saved_design_count: int
