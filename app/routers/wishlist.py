import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.middleware.auth import get_current_user
from app.models.user import User
from app.schemas.wishlist import WishlistItemRead
from app.services.wishlist_service import WishlistService

router = APIRouter()


@router.get("", response_model=list[WishlistItemRead])
def list_wishlist(
    user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> list[WishlistItemRead]:
    return WishlistService(db).list_for_user(user.id)


@router.post("/{product_id}", response_model=WishlistItemRead, status_code=status.HTTP_201_CREATED)
def add_to_wishlist(
    product_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WishlistItemRead:
    return WishlistService(db).add(user.id, product_id)


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_from_wishlist(
    product_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    WishlistService(db).remove(user.id, product_id)


@router.post("/{product_id}/toggle")
def toggle_wishlist(
    product_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    is_wishlisted = WishlistService(db).toggle(user.id, product_id)
    return {"is_wishlisted": is_wishlisted}
