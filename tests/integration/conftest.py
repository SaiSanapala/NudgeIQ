"""Integration-test service availability checks."""

import os

import pytest
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from nudgeiq.settings import Settings


@pytest.fixture
async def service_settings() -> Settings:
    """Provide settings and skip integration tests unless services are reachable."""
    settings = Settings(
        postgres_password=os.environ.get("NUDGEIQ_POSTGRES_PASSWORD", "nudgeiq_dev_only")
    )
    engine = create_async_engine(settings.database_url)
    client = Redis.from_url(settings.redis_url)
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        await client.ping()
    except Exception as exc:
        pytest.skip(f"integration services unavailable: {exc}")
    finally:
        await client.aclose()
        await engine.dispose()
    return settings
