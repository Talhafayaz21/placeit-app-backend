import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.middleware.auth import get_current_user
from app.models.user import User
from app.schemas.notification import NotificationRead
from app.services.notification_service import NotificationService

router = APIRouter()


@router.get("", response_model=list[NotificationRead])
def list_notifications(
    user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> list[NotificationRead]:
    return NotificationService(db).list_for_user(user.id)


@router.get("/unread-count")
def get_unread_count(
    user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> dict:
    return {"unread_count": NotificationService(db).unread_count(user.id)}


@router.patch("/{notification_id}/read", response_model=NotificationRead)
def mark_read(
    notification_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> NotificationRead:
    return NotificationService(db).mark_read(user.id, notification_id)


@router.patch("/read-all", status_code=204)
def mark_all_read(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> None:
    NotificationService(db).mark_all_read(user.id)
