"""Integration tests for PostgreSQL, Redis, and the first migration."""

import subprocess

from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from nudgeiq.settings import Settings


async def test_postgresql_connection(service_settings: Settings) -> None:
    engine = create_async_engine(service_settings.database_url)
    try:
        async with engine.connect() as connection:
            assert (await connection.execute(text("SELECT 1"))).scalar_one() == 1
    finally:
        await engine.dispose()


async def test_redis_connection(service_settings: Settings) -> None:
    client = Redis.from_url(service_settings.redis_url)
    try:
        assert await client.ping() is True
    finally:
        await client.aclose()


async def test_migration_creates_app_metadata(service_settings: Settings) -> None:
    result = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr

    engine = create_async_engine(service_settings.database_url)
    try:
        async with engine.connect() as connection:
            exists = await connection.execute(
                text("SELECT to_regclass('public.app_metadata') IS NOT NULL")
            )
            assert exists.scalar_one() is True
    finally:
        await engine.dispose()
