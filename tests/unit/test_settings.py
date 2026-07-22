"""Tests for environment-backed application settings."""

from nudgeiq.settings import Settings


def test_settings_build_connection_urls() -> None:
    settings = Settings(
        postgres_host="db.internal",
        postgres_port=5544,
        postgres_db="personalization",
        postgres_user="service_user",
        postgres_password="not-a-real-secret",
        redis_host="cache.internal",
        redis_port=6380,
        redis_db=2,
    )

    assert (
        settings.database_url
        == "postgresql+asyncpg://service_user:not-a-real-secret@db.internal:5544/personalization"
    )
    assert (
        settings.sync_database_url
        == "postgresql+psycopg://service_user:not-a-real-secret@db.internal:5544/personalization"
    )
    assert settings.redis_url == "redis://cache.internal:6380/2"
