from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import InvalidTokenError, decode_token
from app.middleware.error_handler import UnauthorizedError
from app.models.user import User
from app.repositories.user_repository import UserRepository

_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency: every protected router uses
    `user: User = Depends(get_current_user)` to get the authenticated
    user, instead of manually parsing the Authorization header itself.
    """
    if credentials is None:
        raise UnauthorizedError("Missing or malformed Authorization header.", code="missing_token")

    try:
        payload = decode_token(credentials.credentials, expected_type="access")
    except InvalidTokenError as exc:
        raise UnauthorizedError("Invalid or expired access token.", code="invalid_token") from exc

    user = UserRepository(db).get_by_id(payload.user_id)
    if user is None:
        raise UnauthorizedError("Account no longer exists.", code="invalid_token")
    if not user.is_active:
        raise UnauthorizedError("This account has been deactivated.", code="account_inactive")

    return user
