"""Base classes and common patterns for AI components."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Generic, Optional, TypeVar
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class AIProviderType(Enum):
    """Supported AI provider types."""
    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"
    LOCAL = "local"


@dataclass
class AIConfig:
    """Configuration for AI provider."""
    provider: AIProviderType
    model: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30
    retry_attempts: int = 3
    retry_delay: float = 1.0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AIConfig":
        """Create config from dictionary."""
        provider = data.get("provider", "openai")
        if isinstance(provider, str):
            provider = AIProviderType(provider)
        
        return cls(
            provider=provider,
            model=data.get("model", "gpt-4"),
            api_key=data.get("api_key"),
            api_base=data.get("api_base"),
            temperature=data.get("temperature", 0.7),
            max_tokens=data.get("max_tokens", 2000),
            timeout=data.get("timeout", 30),
            retry_attempts=data.get("retry_attempts", 3),
            retry_delay=data.get("retry_delay", 1.0),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "provider": self.provider.value,
            "model": self.model,
            "api_key": self.api_key,
            "api_base": self.api_base,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retry_attempts": self.retry_attempts,
            "retry_delay": self.retry_delay,
        }


T = TypeVar('T')


class BaseAIService(ABC, Generic[T]):
    """Base class for AI-powered services."""
    
    def __init__(self, config: AIConfig):
        self.config = config
        self._initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the service."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Cleanup resources."""
        pass
    
    @abstractmethod
    async def process(self, input_data: Any) -> T:
        """Process input and return typed result."""
        pass
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
    
    async def __aenter__(self):
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.shutdown()


class RetryPolicy:
    """Configurable retry policy for AI operations."""
    
    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        retryable_exceptions: tuple = (Exception,),
    ):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.retryable_exceptions = retryable_exceptions
    
    def get_delay(self, attempt: int) -> float:
        """Calculate delay for given attempt number."""
        delay = self.base_delay * (self.exponential_base ** attempt)
        return min(delay, self.max_delay)
    
    def should_retry(self, exception: Exception, attempt: int) -> bool:
        """Determine if operation should be retried."""
        if attempt >= self.max_attempts:
            return False
        return isinstance(exception, self.retryable_exceptions)


@dataclass
class AIMetrics:
    """Metrics for AI operations."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens_used: int = 0
    total_latency_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    
    @property
    def success_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.successful_requests / self.total_requests
    
    @property
    def average_latency_ms(self) -> float:
        if self.successful_requests == 0:
            return 0.0
        return self.total_latency_ms / self.successful_requests
    
    @property
    def cache_hit_rate(self) -> float:
        total_cache_ops = self.cache_hits + self.cache_misses
        if total_cache_ops == 0:
            return 0.0
        return self.cache_hits / total_cache_ops
    
    def record_request(self, success: bool, tokens: int = 0, latency_ms: float = 0.0):
        """Record a request outcome."""
        self.total_requests += 1
        if success:
            self.successful_requests += 1
            self.total_tokens_used += tokens
            self.total_latency_ms += latency_ms
        else:
            self.failed_requests += 1
    
    def record_cache_access(self, hit: bool):
        """Record a cache access."""
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "success_rate": self.success_rate,
            "total_tokens_used": self.total_tokens_used,
            "average_latency_ms": self.average_latency_ms,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": self.cache_hit_rate,
        }
