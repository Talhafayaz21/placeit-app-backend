from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- App ---
    APP_NAME: str = "PlaceIt AI Backend"
    ENVIRONMENT: Literal["local", "staging", "production"] = "local"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # --- Database ---
    DATABASE_URL: str = Field(
        default="postgresql+psycopg2://placeit:placeit@localhost:5432/placeit_ai"
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_ECHO: bool = False

    # --- Redis ---
    REDIS_URL: str = Field(default="redis://localhost:6379/0")

    # --- Celery ---
    CELERY_BROKER_URL: str = Field(default="redis://localhost:6379/1")
    CELERY_RESULT_BACKEND: str = Field(default="redis://localhost:6379/2")

    # --- JWT ---
    JWT_ACCESS_SECRET: str = Field(default="CHANGE_ME_ACCESS_SECRET")
    JWT_REFRESH_SECRET: str = Field(default="CHANGE_ME_REFRESH_SECRET")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30

    # --- CORS ---
    CORS_ORIGINS: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # --- S3 / Object storage ---
    S3_BUCKET: str = Field(default="placeit-ai-uploads")
    S3_REGION: str = Field(default="us-east-1")
    AWS_ACCESS_KEY_ID: str | None = None
    AWS_SECRET_ACCESS_KEY: str | None = None
    S3_ENDPOINT_URL: str | None = None  # set for MinIO/local S3-compatible dev storage

    # --- AI / LLM (used by later modules; defined here so config stays centralized) ---
    OPENAI_API_KEY: str | None = None
    OPENAI_BASE_URL: str | None = None  # override for self-hosted OpenAI-compatible servers
    LLM_MODEL_NAME: str = "gpt-4o-mini"
    YOLO_WEIGHTS_PATH: str = "app/ai/yolo/weights/best.pt"
    SAM2_CHECKPOINT_PATH: str = "app/ai/sam2/weights/sam2.1_hiera_large.pt"
    SAM2_CONFIG_PATH: str = "sam2.1_hiera_l.yaml"
    DEPTH_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Large-hf"
    AI_DEVICE: Literal["cuda", "cpu"] = "cuda"

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached so Settings() is only constructed once per process; every
    module should call get_settings() rather than instantiating Settings
    directly, otherwise .env is re-parsed on every call."""
    return Settings()
