"""OpenAI client wrapper with connection management and retry logic."""

import asyncio
import os
from typing import Optional
from functools import wraps
import logging

try:
    from openai import AsyncOpenAI, OpenAI, APIError, RateLimitError, APIConnectionError
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    AsyncOpenAI = None
    OpenAI = None
    APIError = Exception
    RateLimitError = Exception
    APIConnectionError = Exception

logger = logging.getLogger(__name__)


class AIClientError(Exception):
    """Base exception for AI client errors."""
    pass


class AIConnectionError(AIClientError):
    """Raised when connection to AI service fails."""
    pass


class AIRateLimitError(AIClientError):
    """Raised when rate limit is exceeded."""
    pass


class AIResponseError(AIClientError):
    """Raised when AI response is invalid or unexpected."""
    pass


def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator for retrying async functions with exponential backoff."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except (AIConnectionError, AIRateLimitError) as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            f"Attempt {attempt + 1} failed: {e}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"All {max_retries} attempts failed")
            raise last_exception
        return wrapper
    return decorator


class AIClient:
    """Wrapper for OpenAI API with async support and error handling."""
    
    _instance: Optional['AIClient'] = None
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4-turbo-preview",
        timeout: float = 30.0
    ):
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "openai package is not installed. "
                "Install it with: pip install openai"
            )
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise AIClientError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment "
                "variable or pass api_key parameter."
            )
        
        self.model = model
        self.timeout = timeout
        self._async_client: Optional[AsyncOpenAI] = None
        self._sync_client: Optional[OpenAI] = None
    
    @classmethod
    def get_instance(cls, **kwargs) -> 'AIClient':
        """Get singleton instance of AIClient."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """Reset singleton instance (useful for testing)."""
        cls._instance = None
    
    @property
    def async_client(self) -> AsyncOpenAI:
        """Lazy initialization of async client."""
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                timeout=self.timeout
            )
        return self._async_client
    
    @property
    def sync_client(self) -> OpenAI:
        """Lazy initialization of sync client."""
        if self._sync_client is None:
            self._sync_client = OpenAI(
                api_key=self.api_key,
                timeout=self.timeout
            )
        return self._sync_client
    
    @retry_with_backoff(max_retries=3, base_delay=1.0)
    async def chat_completion_async(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """Send async chat completion request."""
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            if not response.choices:
                raise AIResponseError("Empty response from AI service")
            
            content = response.choices[0].message.content
            if not content:
                raise AIResponseError("Empty content in AI response")
            
            return content
            
        except RateLimitError as e:
            raise AIRateLimitError(f"Rate limit exceeded: {e}") from e
        except APIConnectionError as e:
            raise AIConnectionError(f"Connection failed: {e}") from e
        except APIError as e:
            raise AIClientError(f"API error: {e}") from e
    
    def chat_completion_sync(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2000
    ) -> str:
        """Send synchronous chat completion request."""
        try:
            response = self.sync_client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            if not response.choices:
                raise AIResponseError("Empty response from AI service")
            
            content = response.choices[0].message.content
            if not content:
                raise AIResponseError("Empty content in AI response")
            
            return content
            
        except RateLimitError as e:
            raise AIRateLimitError(f"Rate limit exceeded: {e}") from e
        except APIConnectionError as e:
            raise AIConnectionError(f"Connection failed: {e}") from e
        except APIError as e:
            raise AIClientError(f"API error: {e}") from e
    
    async def close(self):
        """Close client connections."""
        if self._async_client:
            await self._async_client.close()
            self._async_client = None
        if self._sync_client:
            self._sync_client.close()
            self._sync_client = None
