from functools import lru_cache

import redis

from app.core.config import get_settings


@lru_cache
def get_redis_client() -> redis.Redis:
    """Cached singleton so every module sharing the same Redis connection
    pool. redis-py's connection pool is already thread-safe, so a single
    client instance is safe to reuse across requests.
    """
    settings = get_settings()
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
