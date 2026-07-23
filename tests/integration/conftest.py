"""Integration-test service availability checks."""

import os
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from nudgeiq.settings import Settings, get_settings


@pytest.fixture(scope="session", autouse=True)
def isolated_registry_namespace() -> Iterator[str]:
    """Run integration tests in a disposable database and isolated MLflow namespace."""
    namespace = f"pytest-{uuid.uuid4().hex[:10]}"
    database_name = namespace.replace("-", "_")
    previous_namespace = os.environ.get("NUDGEIQ_REGISTRY_NAMESPACE")
    previous_database = os.environ.get("NUDGEIQ_POSTGRES_DB")
    host = os.environ.get("NUDGEIQ_POSTGRES_HOST", "localhost")
    port = int(os.environ.get("NUDGEIQ_POSTGRES_PORT", "5433"))
    user = os.environ.get("NUDGEIQ_POSTGRES_USER", "nudgeiq")
    password = os.environ.get("NUDGEIQ_POSTGRES_PASSWORD", "nudgeiq_dev_only")
    with psycopg.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname="postgres",
        autocommit=True,
    ) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
    os.environ["NUDGEIQ_REGISTRY_NAMESPACE"] = namespace
    os.environ["NUDGEIQ_POSTGRES_DB"] = database_name
    os.environ.setdefault("NUDGEIQ_POSTGRES_USER", user)
    os.environ.setdefault("NUDGEIQ_POSTGRES_PASSWORD", password)
    os.environ.setdefault("NUDGEIQ_POSTGRES_HOST", host)
    os.environ.setdefault("NUDGEIQ_POSTGRES_PORT", str(port))
    get_settings.cache_clear()
    try:
        subprocess.run(
            [str(Path(".venv/bin/alembic").resolve()), "upgrade", "head"],
            check=True,
            cwd=Path(__file__).parents[2],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
        )
        yield namespace
    finally:
        try:
            from mlflow import MlflowClient

            tracking_uri = os.environ.get("NUDGEIQ_MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
            client = MlflowClient(tracking_uri)
            for model in client.search_registered_models():
                if model.name.startswith(namespace + "-"):
                    client.delete_registered_model(model.name)
            for experiment in client.search_experiments():
                if experiment.name.startswith(namespace + "-"):
                    client.delete_experiment(experiment.experiment_id)
        finally:
            with psycopg.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                dbname="postgres",
                autocommit=True,
            ) as connection:
                connection.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s AND pid <> pg_backend_pid()",
                    (database_name,),
                )
                connection.execute(
                    sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(database_name))
                )
    if previous_namespace is None:
        os.environ.pop("NUDGEIQ_REGISTRY_NAMESPACE", None)
    else:
        os.environ["NUDGEIQ_REGISTRY_NAMESPACE"] = previous_namespace
    if previous_database is None:
        os.environ.pop("NUDGEIQ_POSTGRES_DB", None)
    else:
        os.environ["NUDGEIQ_POSTGRES_DB"] = previous_database
    get_settings.cache_clear()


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
