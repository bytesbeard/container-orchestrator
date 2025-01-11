"""OpenAI API client wrapper for the placement advisor.

Provides a unified interface for making API calls with built-in
error handling, retries, and response caching.
"""

import os
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

try:
    from openai import OpenAI, APIError, RateLimitError, APIConnectionError
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    OpenAI = None
    APIError = Exception
    RateLimitError = Exception
    APIConnectionError = Exception

from .cache import get_cache, ResponseCache


@dataclass
class AIResponse:
    """Structured response from the AI API."""
    content: str
    model: str
    usage: Dict[str, int]
    cached: bool = False
    latency_ms: float = 0.0


class AIClientError(Exception):
    """Base exception for AI client errors."""
    pass


class AIClient:
    """Wrapper around OpenAI API with caching and retry logic."""
    
    DEFAULT_MODEL = "gpt-4-turbo-preview"
    MAX_RETRIES = 3
    RETRY_DELAY = 1.0  # seconds
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache: Optional[ResponseCache] = None,
        enable_cache: bool = True,
        cache_ttl: int = 300
    ):
        """Initialize the AI client.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use for completions
            cache: Optional custom cache instance
            enable_cache: Whether to enable response caching
            cache_ttl: Cache TTL in seconds
        """
        if not HAS_OPENAI:
            raise AIClientError(
                "OpenAI package not installed. "
                "Install with: pip install openai"
            )
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise AIClientError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment "
                "variable or pass api_key parameter."
            )
        
        self.model = model or os.getenv("OPENAI_MODEL", self.DEFAULT_MODEL)
        self._client = OpenAI(api_key=self.api_key)
        self._enable_cache = enable_cache
        self._cache_ttl = cache_ttl
        self._cache = cache if cache is not None else get_cache(ttl=cache_ttl)
    
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        use_cache: Optional[bool] = None
    ) -> AIResponse:
        """Get a completion from the AI model.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            use_cache: Override instance cache setting
            
        Returns:
            AIResponse with the completion
            
        Raises:
            AIClientError: On API errors after retries
        """
        should_cache = use_cache if use_cache is not None else self._enable_cache
        
        # Check cache first
        if should_cache:
            cached = self._cache.get(
                prompt=prompt,
                model=self.model,
                system_prompt=system_prompt,
                temperature=temperature
            )
            if cached is not None:
                return AIResponse(
                    content=cached["content"],
                    model=cached["model"],
                    usage=cached["usage"],
                    cached=True,
                    latency_ms=0.0
                )
        
        # Build messages
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Make API call with retries
        response = self._call_with_retry(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Cache the response
        if should_cache:
            self._cache.set(
                prompt=prompt,
                model=self.model,
                value={
                    "content": response.content,
                    "model": response.model,
                    "usage": response.usage
                },
                ttl=self._cache_ttl,
                system_prompt=system_prompt,
                temperature=temperature
            )
        
        return response
    
    def _call_with_retry(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int
    ) -> AIResponse:
        """Make API call with exponential backoff retry."""
        last_error = None
        
        for attempt in range(self.MAX_RETRIES):
            try:
                start_time = time.time()
                
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                return AIResponse(
                    content=response.choices[0].message.content,
                    model=response.model,
                    usage={
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens
                    },
                    cached=False,
                    latency_ms=latency_ms
                )
                
            except RateLimitError as e:
                last_error = e
                delay = self.RETRY_DELAY * (2 ** attempt)
                time.sleep(delay)
                
            except APIConnectionError as e:
                last_error = e
                delay = self.RETRY_DELAY * (2 ** attempt)
                time.sleep(delay)
                
            except APIError as e:
                raise AIClientError(f"API error: {e}") from e
        
        raise AIClientError(
            f"Max retries ({self.MAX_RETRIES}) exceeded. Last error: {last_error}"
        )
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return self._cache.stats()
    
    def clear_cache(self) -> None:
        """Clear the response cache."""
        self._cache.clear()
