import uuid

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.models.order import Order, OrderItem
from app.repositories.base_repository import BaseRepository


class OrderRepository(BaseRepository[Order]):
    model = Order

    def get_by_id(self, id_: uuid.UUID) -> Order | None:
        stmt = (
            select(Order)
            .options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.id == id_)
        )
        return self.db.execute(stmt).unique().scalar_one_or_none()

    def list_for_user(self, user_id: uuid.UUID) -> list[Order]:
        stmt = (
            select(Order)
            .options(joinedload(Order.items).joinedload(OrderItem.product))
            .where(Order.user_id == user_id)
            .order_by(Order.created_at.desc())
        )
        return list(self.db.execute(stmt).unique().scalars().all())

    def count_for_user(self, user_id: uuid.UUID) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(Order).where(Order.user_id == user_id)
        return self.db.execute(stmt).scalar_one()
