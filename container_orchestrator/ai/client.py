"""OpenAI client wrapper with retry logic and error handling."""

import os
import time
from typing import Optional, Dict, Any, List
import logging

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)


class AIClientError(Exception):
    """Base exception for AI client errors."""
    pass


class RateLimitError(AIClientError):
    """Raised when API rate limit is exceeded."""
    pass


class APIConnectionError(AIClientError):
    """Raised when connection to API fails."""
    pass


class AIClient:
    """Wrapper for OpenAI API client with retry logic and error handling."""
    
    DEFAULT_MODEL = "gpt-4"
    DEFAULT_MAX_TOKENS = 2000
    DEFAULT_TEMPERATURE = 0.7
    MAX_RETRIES = 3
    RETRY_DELAY = 1.0
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
        retry_delay: float = RETRY_DELAY
    ):
        """Initialize AI client.
        
        Args:
            api_key: OpenAI API key. If not provided, reads from OPENAI_API_KEY env var.
            model: Model to use for completions.
            max_retries: Maximum number of retry attempts.
            retry_delay: Base delay between retries (exponential backoff).
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is required. Install with: pip install openai")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise AIClientError("OpenAI API key not provided and OPENAI_API_KEY not set")
        
        self.model = model or os.getenv("OPENAI_MODEL", self.DEFAULT_MODEL)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        self._client = openai.OpenAI(api_key=self.api_key)
        logger.info(f"AI client initialized with model: {self.model}")
    
    def complete(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """Send a chat completion request with retry logic.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            **kwargs: Additional arguments passed to API.
            
        Returns:
            The content of the assistant's response.
            
        Raises:
            AIClientError: If all retries fail.
        """
        max_tokens = max_tokens or self.DEFAULT_MAX_TOKENS
        temperature = temperature if temperature is not None else self.DEFAULT_TEMPERATURE
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs
                )
                return response.choices[0].message.content
            
            except openai.RateLimitError as e:
                last_error = RateLimitError(f"Rate limit exceeded: {e}")
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(delay)
            
            except openai.APIConnectionError as e:
                last_error = APIConnectionError(f"Connection failed: {e}")
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"Connection error, retrying in {delay}s (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(delay)
            
            except openai.APIError as e:
                last_error = AIClientError(f"API error: {e}")
                logger.error(f"API error on attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
        
        raise last_error or AIClientError("Unknown error during API call")
    
    def complete_with_system(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> str:
        """Convenience method for system + user message pattern.
        
        Args:
            system_prompt: The system message content.
            user_prompt: The user message content.
            **kwargs: Additional arguments passed to complete().
            
        Returns:
            The assistant's response content.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.complete(messages, **kwargs)
