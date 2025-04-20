"""OpenAI API client wrapper with error handling and retries."""

import os
import time
from typing import Any, Dict, List, Optional

import openai
from openai import OpenAI

from .cache import ResponseCache
from .exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
    ConfigurationError,
)


class AIClient:
    """Client for interacting with OpenAI API."""
    
    DEFAULT_MODEL = "gpt-4-turbo-preview"
    DEFAULT_MAX_TOKENS = 2000
    DEFAULT_TEMPERATURE = 0.7
    MAX_RETRIES = 3
    RETRY_DELAY = 1.0
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache: Optional[ResponseCache] = None
    ):
        """
        Initialize the AI client.
        
        Args:
            api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
            model: Model to use for completions.
            cache: Optional response cache instance.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ConfigurationError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment "
                "variable or pass api_key parameter."
            )
        
        self.model = model or self.DEFAULT_MODEL
        self.cache = cache or ResponseCache()
        
        try:
            self._client = OpenAI(api_key=self.api_key)
        except Exception as e:
            raise ConfigurationError(f"Failed to initialize OpenAI client: {e}")
    
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context: Optional[Dict] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        use_cache: bool = True
    ) -> str:
        """
        Generate a completion for the given prompt.
        
        Args:
            prompt: The user prompt to complete.
            system_prompt: Optional system prompt for context.
            context: Additional context for cache key generation.
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature (0-2).
            use_cache: Whether to use response caching.
            
        Returns:
            The generated completion text.
            
        Raises:
            APIConnectionError: If unable to connect to the API.
            APIRateLimitError: If rate limit is exceeded.
            APIResponseError: If API returns an error.
        """
        # Check cache first
        if use_cache:
            cache_context = {**(context or {}), "model": self.model}
            cached_response = self.cache.get(prompt, cache_context)
            if cached_response is not None:
                return cached_response
        
        # Build messages
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Make request with retries
        response_text = self._make_request_with_retry(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        # Cache successful response
        if use_cache:
            self.cache.set(prompt, response_text, cache_context)
        
        return response_text
    
    def _make_request_with_retry(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float
    ) -> str:
        """Make API request with exponential backoff retry."""
        last_error: Optional[Exception] = None
        
        for attempt in range(self.MAX_RETRIES):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                if not response.choices:
                    raise APIResponseError("Empty response from API")
                
                content = response.choices[0].message.content
                if content is None:
                    raise APIResponseError("No content in API response")
                
                return content
                
            except openai.RateLimitError as e:
                # Extract retry-after if available
                retry_after = getattr(e, 'retry_after', None)
                if attempt == self.MAX_RETRIES - 1:
                    raise APIRateLimitError(retry_after=retry_after)
                
                wait_time = retry_after or (self.RETRY_DELAY * (2 ** attempt))
                time.sleep(wait_time)
                last_error = e
                
            except openai.APIConnectionError as e:
                if attempt == self.MAX_RETRIES - 1:
                    raise APIConnectionError(
                        message="Failed to connect to OpenAI API",
                        original_error=e
                    )
                time.sleep(self.RETRY_DELAY * (2 ** attempt))
                last_error = e
                
            except openai.APIStatusError as e:
                # Don't retry client errors (4xx)
                if e.status_code and 400 <= e.status_code < 500:
                    raise APIResponseError(
                        message=str(e),
                        status_code=e.status_code
                    )
                
                if attempt == self.MAX_RETRIES - 1:
                    raise APIResponseError(
                        message=str(e),
                        status_code=getattr(e, 'status_code', None)
                    )
                time.sleep(self.RETRY_DELAY * (2 ** attempt))
                last_error = e
                
            except Exception as e:
                if attempt == self.MAX_RETRIES - 1:
                    raise APIResponseError(f"Unexpected error: {e}")
                time.sleep(self.RETRY_DELAY)
                last_error = e
        
        # Should not reach here, but just in case
        raise APIResponseError(f"Max retries exceeded: {last_error}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return self.cache.get_stats()
    
    def clear_cache(self) -> int:
        """Clear the response cache."""
        return self.cache.clear()
