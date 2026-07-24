import uuid

from sqlalchemy.orm import Session

from app.middleware.error_handler import NotFoundError
from app.models.saved_design import SavedDesign
from app.repositories.saved_design_repository import SavedDesignRepository
from app.schemas.saved_design import SavedDesignCreateRequest


class SavedDesignService:
    def __init__(self, db: Session):
        self.db = db
        self.designs = SavedDesignRepository(db)

    def list_for_user(self, user_id: uuid.UUID) -> list[SavedDesign]:
        return self.designs.list_for_user(user_id)

    def create(self, user_id: uuid.UUID, payload: SavedDesignCreateRequest) -> SavedDesign:
        design = SavedDesign(
            user_id=user_id,
            name=payload.name,
            thumbnail_url=payload.thumbnail_url,
            product_ids=payload.product_ids,
            scan_result=payload.scan_result,
        )
        return self.designs.create(design)

    def delete(self, user_id: uuid.UUID, design_id: uuid.UUID) -> None:
        design = self.designs.get_by_id(design_id)
        if design is None or design.user_id != user_id:
            raise NotFoundError("Saved design not found.")
        self.designs.delete(design)
