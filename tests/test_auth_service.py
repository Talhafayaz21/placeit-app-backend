import uuid

import pytest
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.core.security import decode_token
from app.middleware.error_handler import ConflictError, UnauthorizedError
from app.services.auth_service import AuthService


@pytest.fixture
def db() -> Session:
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()


def unique_email() -> str:
    return f"auth-test-{uuid.uuid4()}@example.com"


def test_register_creates_user_and_returns_tokens(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    user, tokens = service.register(full_name="Test User", email=email, password="strongpassword123")

    assert user.email == email
    assert tokens.access_token
    assert tokens.refresh_token

    payload = decode_token(tokens.access_token, expected_type="access")
    assert payload.user_id == user.id


def test_register_duplicate_email_raises_conflict(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    service.register(full_name="First", email=email, password="strongpassword123")

    with pytest.raises(ConflictError):
        service.register(full_name="Second", email=email, password="anotherpassword")


def test_login_with_correct_and_incorrect_password(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    service.register(full_name="Test User", email=email, password="correctpassword")

    user, tokens = service.login(email=email, password="correctpassword")
    assert user.email == email

    with pytest.raises(UnauthorizedError):
        service.login(email=email, password="wrongpassword")

    with pytest.raises(UnauthorizedError):
        service.login(email="nonexistent@example.com", password="whatever123")


def test_refresh_rotates_token_and_old_one_becomes_invalid(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    _, original_tokens = service.register(
        full_name="Test User", email=email, password="strongpassword123"
    )

    new_tokens = service.refresh(original_tokens.refresh_token)
    assert new_tokens.access_token != original_tokens.access_token
    assert new_tokens.refresh_token != original_tokens.refresh_token

    # The original refresh token was single-use; replaying it must fail.
    with pytest.raises(UnauthorizedError):
        service.refresh(original_tokens.refresh_token)

    # The new one should still work.
    newer_tokens = service.refresh(new_tokens.refresh_token)
    assert newer_tokens.access_token


def test_logout_revokes_refresh_token(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    _, tokens = service.register(full_name="Test User", email=email, password="strongpassword123")

    service.logout(tokens.refresh_token)

    with pytest.raises(UnauthorizedError):
        service.refresh(tokens.refresh_token)


def test_password_reset_flow(db: Session) -> None:
    service = AuthService(db)
    email = unique_email()
    service.register(full_name="Test User", email=email, password="oldpassword123")

    reset_token = service.request_password_reset(email)
    assert reset_token is not None

    service.reset_password(reset_token, "brandnewpassword456")

    # Old password no longer works, new one does.
    with pytest.raises(UnauthorizedError):
        service.login(email=email, password="oldpassword123")

    user, _ = service.login(email=email, password="brandnewpassword456")
    assert user.email == email

    # Reset token is single-use.
    with pytest.raises(UnauthorizedError):
        service.reset_password(reset_token, "yetanotherpassword")


def test_password_reset_for_nonexistent_email_returns_none(db: Session) -> None:
    service = AuthService(db)
    result = service.request_password_reset("doesnotexist@example.com")
    assert result is None
