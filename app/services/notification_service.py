import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.notification import Notification, NotificationType
from app.repositories.notification_repository import NotificationRepository


class NotificationService:
    def __init__(self, db: Session):
        self.db = db
        self.notifications = NotificationRepository(db)

    def list_for_user(self, user_id: uuid.UUID) -> list[Notification]:
        return self.notifications.list_for_user(user_id)

    def unread_count(self, user_id: uuid.UUID) -> int:
        return self.notifications.count_unread(user_id)

    def create(
        self, user_id: uuid.UUID, *, title: str, body: str, type: NotificationType
    ) -> Notification:
        """Called by other services (e.g. OrderService after checkout)
        to push a notification - not exposed directly as a user-facing
        "create my own notification" endpoint."""
        return self.notifications.create(
            Notification(user_id=user_id, title=title, body=body, type=type)
        )

    def mark_read(self, user_id: uuid.UUID, notification_id: uuid.UUID) -> Notification:
        notification = self.notifications.get_by_id(notification_id)
        if notification is None or notification.user_id != user_id:
            raise NotFoundError("Notification not found.")
        return self.notifications.update(notification, is_read=True)

    def mark_all_read(self, user_id: uuid.UUID) -> None:
        self.notifications.mark_all_read(user_id)
