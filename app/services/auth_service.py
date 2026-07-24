import uuid

from sqlalchemy.orm import Session

from app.core.redis import get_redis_client
from app.core.security import (
    InvalidTokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.middleware.error_handler import ConflictError, UnauthorizedError
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.schemas.auth import TokenPair

_REVOKED_JTI_PREFIX = "revoked_jti:"


class AuthService:
    def __init__(self, db: Session):
        self.db = db
        self.users = UserRepository(db)
        self.redis = get_redis_client()

    def register(self, *, full_name: str, email: str, password: str) -> tuple[User, TokenPair]:
        if self.users.email_exists(email):
            raise ConflictError("An account with this email already exists.", code="email_taken")

        user = User(
            email=email,
            hashed_password=hash_password(password),
            full_name=full_name,
        )
        user = self.users.create(user)
        return user, self._issue_tokens(user.id)

    def login(self, *, email: str, password: str) -> tuple[User, TokenPair]:
        user = self.users.get_by_email(email)
        if user is None or not verify_password(password, user.hashed_password):
            raise UnauthorizedError("Incorrect email or password.", code="invalid_credentials")
        if not user.is_active:
            raise UnauthorizedError("This account has been deactivated.", code="account_inactive")

        return user, self._issue_tokens(user.id)

    def refresh(self, refresh_token: str) -> TokenPair:
        try:
            payload = decode_token(refresh_token, expected_type="refresh")
        except InvalidTokenError as exc:
            raise UnauthorizedError("Invalid or expired refresh token.", code="invalid_token") from exc

        if self._is_revoked(payload.jti):
            raise UnauthorizedError("This refresh token has been revoked.", code="token_revoked")

        user = self.users.get_by_id(payload.user_id)
        if user is None or not user.is_active:
            raise UnauthorizedError("Account no longer exists or is inactive.", code="invalid_token")

        # Rotate: revoke the token just used so it can't be replayed, and
        # issue a fresh pair. This limits the blast radius of a leaked
        # refresh token to a single use.
        self._revoke(payload.jti)
        return self._issue_tokens(user.id)

    def logout(self, refresh_token: str) -> None:
        try:
            payload = decode_token(refresh_token, expected_type="refresh")
        except InvalidTokenError:
            # Already invalid/expired - logging out is a no-op, not an error.
            return
        self._revoke(payload.jti)

    def request_password_reset(self, email: str) -> str | None:
        """Returns a reset token if the account exists, else None. The
        router/caller must respond identically either way (generic
        "if that email exists, we sent a reset link" message) so this
        endpoint can't be used to enumerate registered emails."""
        user = self.users.get_by_email(email)
        if user is None:
            return None

        reset_token = create_access_token(user.id)  # short-lived, reuses access-token expiry
        self.redis.set(f"password_reset:{reset_token}", str(user.id), ex=900)  # 15 min
        return reset_token

    def reset_password(self, reset_token: str, new_password: str) -> None:
        stored_user_id = self.redis.get(f"password_reset:{reset_token}")
        if stored_user_id is None:
            raise UnauthorizedError("This reset link is invalid or has expired.", code="invalid_reset_token")

        user = self.users.get_by_id(uuid.UUID(stored_user_id))
        if user is None:
            raise UnauthorizedError("This reset link is invalid or has expired.", code="invalid_reset_token")

        self.users.update(user, hashed_password=hash_password(new_password))
        self.redis.delete(f"password_reset:{reset_token}")

    def _issue_tokens(self, user_id: uuid.UUID) -> TokenPair:
        return TokenPair(
            access_token=create_access_token(user_id),
            refresh_token=create_refresh_token(user_id),
        )

    def _revoke(self, jti: str) -> None:
        # TTL matches the max refresh-token lifetime so the blacklist
        # entry doesn't outlive any token that could reference it.
        from app.core.config import get_settings

        ttl_seconds = get_settings().REFRESH_TOKEN_EXPIRE_DAYS * 24 * 3600
        self.redis.set(f"{_REVOKED_JTI_PREFIX}{jti}", "1", ex=ttl_seconds)

    def _is_revoked(self, jti: str) -> bool:
        return self.redis.exists(f"{_REVOKED_JTI_PREFIX}{jti}") == 1
