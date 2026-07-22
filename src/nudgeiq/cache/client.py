"""Async Redis client lifecycle and dependency."""

from typing import cast

from fastapi import Request
from redis.asyncio import Redis


class RedisClient:
    """Own the application's Redis connection pool."""

    def __init__(self, redis_url: str) -> None:
        self.client: Redis = cast(
            Redis, Redis.from_url(redis_url, encoding="utf-8", decode_responses=True)
        )

    async def close(self) -> None:
        """Close the Redis connection pool."""
        await self.client.aclose()


async def get_redis(request: Request) -> Redis:
    """Provide the shared asynchronous Redis client."""
    redis_client: RedisClient = request.app.state.redis
    return redis_client.client
