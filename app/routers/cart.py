import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.middleware.auth import get_current_user
from app.models.user import User
from app.schemas.cart import AddToCartRequest, CartSummary, UpdateCartItemRequest
from app.services.cart_service import CartService

router = APIRouter()


@router.get("", response_model=CartSummary)
def get_cart(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> CartSummary:
    return CartService(db).get_summary(user.id)


@router.post("/items", response_model=CartSummary, status_code=status.HTTP_201_CREATED)
def add_item(
    payload: AddToCartRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CartSummary:
    service = CartService(db)
    service.add_item(user.id, payload)
    return service.get_summary(user.id)


@router.patch("/items/{item_id}", response_model=CartSummary)
def update_item_quantity(
    item_id: uuid.UUID,
    payload: UpdateCartItemRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CartSummary:
    service = CartService(db)
    service.update_quantity(user.id, item_id, payload.quantity)
    return service.get_summary(user.id)


@router.delete("/items/{item_id}", response_model=CartSummary)
def remove_item(
    item_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CartSummary:
    service = CartService(db)
    service.remove_item(user.id, item_id)
    return service.get_summary(user.id)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def clear_cart(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> None:
    CartService(db).clear(user.id)
