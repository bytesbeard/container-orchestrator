"""OpenAI client wrapper with retry logic and error handling."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

import openai
from openai import AsyncOpenAI

from .base import AIConfig, AIProviderType, RetryPolicy, AIMetrics

logger = logging.getLogger(__name__)


class AIClientError(Exception):
    """Base exception for AI client errors."""
    pass


class RateLimitError(AIClientError):
    """Rate limit exceeded."""
    pass


class AuthenticationError(AIClientError):
    """Authentication failed."""
    pass


class AIClient:
    """Async OpenAI client with retry logic and metrics."""
    
    def __init__(self, config: AIConfig):
        self.config = config
        self._client: Optional[AsyncOpenAI] = None
        self._metrics = AIMetrics()
        self._retry_policy = RetryPolicy(
            max_attempts=config.retry_attempts,
            base_delay=config.retry_delay,
            retryable_exceptions=(openai.RateLimitError, openai.APIConnectionError),
        )
    
    async def initialize(self) -> None:
        """Initialize the OpenAI client."""
        if self._client is not None:
            return
        
        client_kwargs = {
            "api_key": self.config.api_key,
            "timeout": self.config.timeout,
        }
        
        if self.config.api_base:
            client_kwargs["base_url"] = self.config.api_base
        
        self._client = AsyncOpenAI(**client_kwargs)
        logger.info(f"AI client initialized with model: {self.config.model}")
    
    async def close(self) -> None:
        """Close the client connection."""
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("AI client closed")
    
    @property
    def metrics(self) -> AIMetrics:
        """Get client metrics."""
        return self._metrics
    
    async def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        """Generate a completion with retry logic."""
        if self._client is None:
            await self.initialize()
        
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        
        attempt = 0
        last_exception = None
        
        while attempt < self._retry_policy.max_attempts:
            try:
                start_time = time.time()
                
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                
                if response_format:
                    kwargs["response_format"] = response_format
                
                response = await self._client.chat.completions.create(**kwargs)
                
                latency_ms = (time.time() - start_time) * 1000
                tokens_used = response.usage.total_tokens if response.usage else 0
                
                self._metrics.record_request(
                    success=True,
                    tokens=tokens_used,
                    latency_ms=latency_ms,
                )
                
                content = response.choices[0].message.content
                logger.debug(f"Completion successful: {tokens_used} tokens, {latency_ms:.2f}ms")
                return content
                
            except openai.RateLimitError as e:
                last_exception = RateLimitError(str(e))
                logger.warning(f"Rate limit hit, attempt {attempt + 1}")
            except openai.AuthenticationError as e:
                self._metrics.record_request(success=False)
                raise AuthenticationError(f"Authentication failed: {e}")
            except openai.APIConnectionError as e:
                last_exception = AIClientError(f"Connection error: {e}")
                logger.warning(f"Connection error, attempt {attempt + 1}")
            except Exception as e:
                self._metrics.record_request(success=False)
                raise AIClientError(f"Unexpected error: {e}")
            
            if self._retry_policy.should_retry(last_exception, attempt):
                delay = self._retry_policy.get_delay(attempt)
                logger.info(f"Retrying in {delay:.2f}s...")
                await asyncio.sleep(delay)
                attempt += 1
            else:
                break
        
        self._metrics.record_request(success=False)
        raise last_exception or AIClientError("Max retries exceeded")
    
    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a JSON completion."""
        return await self.complete(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    
    async def __aenter__(self):
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
