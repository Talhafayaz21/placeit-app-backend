import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.common import PaginatedResponse
from app.schemas.product import (
    ProductCreateRequest,
    ProductFilterParams,
    ProductRead,
    ProductUpdateRequest,
)
from app.services.product_service import ProductService

router = APIRouter()


@router.get("", response_model=PaginatedResponse[ProductRead])
def list_products(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PaginatedResponse[ProductRead]:
    items, total = ProductService(db).list_products(page=page, page_size=page_size)
    return PaginatedResponse[ProductRead](
        items=[ProductRead.model_validate(p) for p in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/search", response_model=list[ProductRead])
def search_products(
    q: str = Query(min_length=1),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ProductRead]:
    return ProductService(db).search(q, page=page, page_size=page_size)


@router.get("/filter", response_model=list[ProductRead])
def filter_products(
    filters: ProductFilterParams = Depends(),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ProductRead]:
    return ProductService(db).filter_products(filters, page=page, page_size=page_size)


@router.get("/category/{category_id}", response_model=list[ProductRead])
def list_products_by_category(category_id: uuid.UUID, db: Session = Depends(get_db)) -> list[ProductRead]:
    return ProductService(db).list_by_category(category_id)


@router.get("/{product_id}", response_model=ProductRead)
def get_product(product_id: uuid.UUID, db: Session = Depends(get_db)) -> ProductRead:
    return ProductService(db).get_by_id_or_raise(product_id)


@router.post("", response_model=ProductRead, status_code=status.HTTP_201_CREATED)
def create_product(payload: ProductCreateRequest, db: Session = Depends(get_db)) -> ProductRead:
    return ProductService(db).create(payload)


@router.patch("/{product_id}", response_model=ProductRead)
def update_product(
    product_id: uuid.UUID, payload: ProductUpdateRequest, db: Session = Depends(get_db)
) -> ProductRead:
    return ProductService(db).update(product_id, payload)


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_product(product_id: uuid.UUID, db: Session = Depends(get_db)) -> None:
    ProductService(db).delete(product_id)
