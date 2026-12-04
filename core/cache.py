import json
import logging

import fakeredis

logger = logging.getLogger(__name__)

# One shared client, so every feature's cache lives in the same store.
_client = fakeredis.FakeRedis(decode_responses=True)


class Cache:
    """A namespaced cache. Each feature uses its own namespace,
    so invalidating one feature never clears another's entries.

    Example:
        cache = Cache("customers")
        cache.set("limit:5", response)
        cache.get("limit:5")
    """

    def __init__(self, namespace, ttl=90):
        self.namespace = namespace
        self.ttl = ttl
        self.client = _client

    def make_key(self, key):
        return f"{self.namespace}:{key}"

    def get(self, key):
        """Return the cached value, or None."""
        full_key = self.make_key(key)
        cached = self.client.get(full_key)

        if cached is None:
            logger.debug("Cache MISS: %s", full_key)
            return None

        logger.debug("Cache HIT: %s", full_key)
        return json.loads(cached)

    def set(self, key, value):
        """Cache a JSON-serializable value for ttl seconds."""
        self.client.set(self.make_key(key), json.dumps(value), ex=self.ttl)

    def invalidate(self):
        """Remove every cached entry in this namespace only."""
        keys = list(self.client.scan_iter(match=f"{self.namespace}:*"))
        if keys:
            self.client.delete(*keys)
        logger.debug("Invalidated cache namespace: %s (%d keys)", self.namespace, len(keys))