from fastapi import APIRouter

from app.routers import (
    auth,
    cart,
    categories,
    health,
    notifications,
    orders,
    products,
    saved_designs,
    users,
    wishlist,
)

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(categories.router, prefix="/categories", tags=["categories"])
api_router.include_router(products.router, prefix="/products", tags=["products"])
api_router.include_router(cart.router, prefix="/cart", tags=["cart"])
api_router.include_router(orders.router, prefix="/orders", tags=["orders"])
api_router.include_router(wishlist.router, prefix="/wishlist", tags=["wishlist"])
api_router.include_router(saved_designs.router, prefix="/saved-designs", tags=["saved-designs"])
api_router.include_router(notifications.router, prefix="/notifications", tags=["notifications"])

# AI routers register here once built.
# from app.routers import ai
# api_router.include_router(ai.router, prefix="/ai", tags=["ai"])
