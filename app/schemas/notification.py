from app.models.notification import NotificationType
from app.schemas.common import IDTimestampMixin, ORMBase


class NotificationRead(ORMBase, IDTimestampMixin):
    title: str
    body: str
    type: NotificationType
    is_read: bool
