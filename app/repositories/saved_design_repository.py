import uuid

from sqlalchemy import select

from app.models.saved_design import SavedDesign
from app.repositories.base_repository import BaseRepository


class SavedDesignRepository(BaseRepository[SavedDesign]):
    model = SavedDesign

    def list_for_user(self, user_id: uuid.UUID) -> list[SavedDesign]:
        stmt = (
            select(SavedDesign)
            .where(SavedDesign.user_id == user_id)
            .order_by(SavedDesign.created_at.desc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def count_for_user(self, user_id: uuid.UUID) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(SavedDesign).where(SavedDesign.user_id == user_id)
        return self.db.execute(stmt).scalar_one()
