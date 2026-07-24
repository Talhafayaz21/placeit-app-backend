from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.middleware.auth import get_current_user
from app.models.user import User
from app.schemas.user import UserProfileStats, UserRead, UserUpdateRequest
from app.services.user_service import UserService

router = APIRouter()


@router.get("/me", response_model=UserRead)
def get_me(user: User = Depends(get_current_user)) -> User:
    return user


@router.patch("/me", response_model=UserRead)
def update_me(
    payload: UserUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> User:
    return UserService(db).update_profile(user.id, full_name=payload.full_name)


@router.get("/me/stats", response_model=UserProfileStats)
def get_my_stats(
    user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> UserProfileStats:
    return UserService(db).get_profile_stats(user.id)
