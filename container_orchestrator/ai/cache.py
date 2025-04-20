"""Caching layer for AI API responses."""

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .exceptions import CacheError


@dataclass
class CacheEntry:
    """Represents a cached item with expiration."""
    value: Any
    expires_at: float
    created_at: float = field(default_factory=time.time)
    
    def is_expired(self) -> bool:
        """Check if the cache entry has expired."""
        return time.time() > self.expires_at


class ResponseCache:
    """Thread-safe in-memory cache for AI API responses."""
    
    def __init__(self, default_ttl: int = 300, max_size: int = 1000):
        """
        Initialize the response cache.
        
        Args:
            default_ttl: Default time-to-live in seconds (default: 5 minutes)
            max_size: Maximum number of entries to store
        """
        self._cache: Dict[str, CacheEntry] = {}
        self._default_ttl = default_ttl
        self._max_size = max_size
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
    
    def _generate_key(self, prompt: str, context: Optional[Dict] = None) -> str:
        """Generate a cache key from prompt and context."""
        try:
            key_data = {
                "prompt": prompt,
                "context": context or {}
            }
            key_string = json.dumps(key_data, sort_keys=True)
            return hashlib.sha256(key_string.encode()).hexdigest()
        except (TypeError, ValueError) as e:
            raise CacheError(f"Failed to generate cache key: {e}")
    
    def get(self, prompt: str, context: Optional[Dict] = None) -> Optional[Any]:
        """Retrieve a cached response if available and not expired."""
        key = self._generate_key(prompt, context)
        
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
        value: Any,
        context: Optional[Dict] = None,
        ttl: Optional[int] = None
    ) -> None:
        """Cache a response with optional custom TTL."""
        key = self._generate_key(prompt, context)
        ttl = ttl if ttl is not None else self._default_ttl
        
        with self._lock:
            # Evict expired entries if we're at capacity
            if len(self._cache) >= self._max_size:
                self._evict_expired()
            
            # If still at capacity, evict oldest entries
            if len(self._cache) >= self._max_size:
                self._evict_oldest(len(self._cache) - self._max_size + 1)
            
            self._cache[key] = CacheEntry(
                value=value,
                expires_at=time.time() + ttl
            )
    
    def _evict_expired(self) -> int:
        """Remove all expired entries. Must be called with lock held."""
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry.is_expired()
        ]
        for key in expired_keys:
            del self._cache[key]
        return len(expired_keys)
    
    def _evict_oldest(self, count: int) -> None:
        """Remove the oldest entries. Must be called with lock held."""
        if count <= 0:
            return
        
        sorted_entries = sorted(
            self._cache.items(),
            key=lambda x: x[1].created_at
        )
        
        for key, _ in sorted_entries[:count]:
            del self._cache[key]
    
    def invalidate(self, prompt: str, context: Optional[Dict] = None) -> bool:
        """Invalidate a specific cache entry."""
        key = self._generate_key(prompt, context)
        
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self) -> int:
        """Clear all cached entries. Returns number of entries cleared."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._hits = 0
            self._misses = 0
            return count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total_requests = self._hits + self._misses
            hit_rate = self._hits / total_requests if total_requests > 0 else 0.0
            
            return {
                "size": len(self._cache),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "default_ttl": self._default_ttl
            }
    
    def __len__(self) -> int:
        """Return the number of cached entries."""
        with self._lock:
            return len(self._cache)
