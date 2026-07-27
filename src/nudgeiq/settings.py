"""Application configuration loaded from the environment."""

from functools import lru_cache

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the API and its required infrastructure."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="NUDGEIQ_",
        extra="ignore",
    )

    app_name: str = "NudgeIQ"
    environment: str = "development"
    debug: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    demo_mode: bool = False
    demo_admin_actions_enabled: bool = False
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "nudgeiq"
    postgres_user: str = "nudgeiq"
    postgres_password: str
    redis_host: str = "localhost"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_db: int = Field(default=0, ge=0)
    logging_level: str = "INFO"
    event_future_tolerance_seconds: int = Field(default=300, ge=0, le=86400)
    prefect_api_url: str = "http://localhost:4200/api"
    mlflow_tracking_uri: str = "http://localhost:5001"
    monitoring_artifact_root: str = "artifacts/monitoring"
    monitoring_config_path: str = "configs/monitoring.json"
    shadow_artifact_root: str = "artifacts/shadow"
    shadow_timeout_seconds: float = Field(default=2.0, gt=0.0, le=30.0)
    feature_snapshot_retention_days: int = Field(default=30, ge=1, le=365)
    candidate_evidence_retention_days: int = Field(default=30, ge=1, le=365)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sync_database_url(self) -> str:
        return self.database_url.replace("postgresql+asyncpg", "postgresql+psycopg")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
