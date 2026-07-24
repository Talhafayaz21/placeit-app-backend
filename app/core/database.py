from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.DATABASE_URL,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    echo=settings.DB_ECHO,
    pool_pre_ping=True,  # avoids "server closed the connection unexpectedly" after idle
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    """Every ORM model in app/models/ inherits from this."""

    pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a session, guarantees it's closed even
    if the request handler raises. Routers depend on this via
    `db: Session = Depends(get_db)` — they never construct sessions
    themselves.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
