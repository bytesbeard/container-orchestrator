"""Caching utilities for AI API responses.

Provides an in-memory cache with TTL support to reduce API calls
and improve response times for repeated queries.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from threading import Lock


@dataclass
class CacheEntry:
    """A single cache entry with expiration."""
    value: Any
    expires_at: float
    
    def is_expired(self) -> bool:
        """Check if this entry has expired."""
        return time.time() > self.expires_at


class ResponseCache:
    """Thread-safe in-memory cache for API responses.
    
    Caches responses based on a hash of the request parameters,
    with configurable TTL (time-to-live) for entries.
    """
    
    def __init__(self, default_ttl: int = 300, max_entries: int = 1000):
        """Initialize the cache.
        
        Args:
            default_ttl: Default time-to-live in seconds (default: 5 minutes)
            max_entries: Maximum number of entries before cleanup
        """
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = Lock()
        self._default_ttl = default_ttl
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0
    
    def _generate_key(self, prompt: str, model: str, **kwargs) -> str:
        """Generate a cache key from request parameters."""
        key_data = {
            "prompt": prompt,
            "model": model,
            **kwargs
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_string.encode()).hexdigest()
    
    def get(self, prompt: str, model: str, **kwargs) -> Optional[Any]:
        """Retrieve a cached response if available and not expired.
        
        Args:
            prompt: The prompt used for the request
            model: The model name
            **kwargs: Additional parameters that affect the response
            
        Returns:
            Cached value if found and not expired, None otherwise
        """
        key = self._generate_key(prompt, model, **kwargs)
        
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return None
            
            if entry.is_expired():
                del self._cache[key]
                self._misses += 1
                return None
            
            self._hits += 1
            return entry.value
    
    def set(
        self,
        prompt: str,
        model: str,
        value: Any,
        ttl: Optional[int] = None,
        **kwargs
    ) -> None:
        """Store a response in the cache.
        
        Args:
            prompt: The prompt used for the request
            model: The model name
            value: The response to cache
            ttl: Time-to-live in seconds (uses default if not specified)
            **kwargs: Additional parameters that affect the response
        """
        key = self._generate_key(prompt, model, **kwargs)
        ttl = ttl if ttl is not None else self._default_ttl
        expires_at = time.time() + ttl
        
        with self._lock:
            # Cleanup if we're at capacity
            if len(self._cache) >= self._max_entries:
                self._cleanup_expired()
            
            # If still at capacity, remove oldest entries
            if len(self._cache) >= self._max_entries:
                self._evict_oldest(self._max_entries // 4)
            
            self._cache[key] = CacheEntry(value=value, expires_at=expires_at)
    
    def _cleanup_expired(self) -> int:
        """Remove all expired entries. Must be called with lock held."""
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry.is_expired()
        ]
        for key in expired_keys:
            del self._cache[key]
        return len(expired_keys)
    
    def _evict_oldest(self, count: int) -> None:
        """Evict the oldest entries. Must be called with lock held."""
        sorted_entries = sorted(
            self._cache.items(),
            key=lambda x: x[1].expires_at
        )
        for key, _ in sorted_entries[:count]:
            del self._cache[key]
    
    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0.0
            return {
                "entries": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "max_entries": self._max_entries,
                "default_ttl": self._default_ttl
            }


# Global cache instance
_global_cache: Optional[ResponseCache] = None


def get_cache(ttl: int = 300, max_entries: int = 1000) -> ResponseCache:
    """Get or create the global cache instance."""
    global _global_cache
    if _global_cache is None:
        _global_cache = ResponseCache(default_ttl=ttl, max_entries=max_entries)
    return _global_cache
