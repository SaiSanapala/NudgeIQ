"""Integration-test service availability checks."""

import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from nudgeiq.settings import Settings


@pytest.fixture(scope="session", autouse=True)
def isolated_registry_namespace() -> Iterator[str]:
    """Keep integration MLflow aliases separate and quarantine temporary PostgreSQL artifacts."""
    namespace = f"pytest-{uuid.uuid4().hex[:10]}"
    previous = os.environ.get("NUDGEIQ_REGISTRY_NAMESPACE")
    os.environ["NUDGEIQ_REGISTRY_NAMESPACE"] = namespace
    started = datetime.now(UTC)
    yield namespace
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
    except Exception:
        pass
    try:
        import psycopg

        settings = Settings(
            postgres_password=os.environ.get("NUDGEIQ_POSTGRES_PASSWORD", "nudgeiq_dev_only")
        )
        with psycopg.connect(settings.sync_database_url.replace("+psycopg", "")) as connection:
            connection.execute(
                """UPDATE model_versions SET training_status='failed',
                   error_message='integration-test artifact quarantined at session cleanup'
                   WHERE created_at >= %s AND training_status='completed'
                   AND (artifact_path LIKE '%%pytest-%%' OR artifact_path LIKE '/tmp/%%'
                        OR artifact_path LIKE '/private/var/%%')""",
                (started,),
            )
    except Exception:
        pass
    if previous is None:
        os.environ.pop("NUDGEIQ_REGISTRY_NAMESPACE", None)
    else:
        os.environ["NUDGEIQ_REGISTRY_NAMESPACE"] = previous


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
