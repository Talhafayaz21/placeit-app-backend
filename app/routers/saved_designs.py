import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.middleware.auth import get_current_user
from app.models.user import User
from app.schemas.saved_design import SavedDesignCreateRequest, SavedDesignRead
from app.services.saved_design_service import SavedDesignService

router = APIRouter()


@router.get("", response_model=list[SavedDesignRead])
def list_saved_designs(
    user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> list[SavedDesignRead]:
    return SavedDesignService(db).list_for_user(user.id)


@router.post("", response_model=SavedDesignRead, status_code=status.HTTP_201_CREATED)
def create_saved_design(
    payload: SavedDesignCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SavedDesignRead:
    return SavedDesignService(db).create(user.id, payload)


@router.delete("/{design_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_saved_design(
    design_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    SavedDesignService(db).delete(user.id, design_id)
