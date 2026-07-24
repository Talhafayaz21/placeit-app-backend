from app.schemas.common import IDTimestampMixin, ORMBase
from app.schemas.product import ProductRead


class WishlistItemRead(ORMBase, IDTimestampMixin):
    product: ProductRead
