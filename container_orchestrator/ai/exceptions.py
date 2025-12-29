"""Custom exceptions for the AI module.

This module defines a hierarchy of exceptions for handling
various error conditions in the AI-powered analysis components.
"""

from typing import Any, Dict, Optional


class AIModuleError(Exception):
    """Base exception for all AI module errors.
    
    Attributes:
        message: Human-readable error description.
        details: Additional context about the error.
    """
    
    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the exception.
        
        Args:
            message: Description of what went wrong.
            details: Optional dictionary with additional context.
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def __str__(self) -> str:
        """Return string representation with details if present."""
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for JSON serialization."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class OpenAIClientError(AIModuleError):
    """Errors related to OpenAI API communication."""
    
    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response_body: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize OpenAI client error.
        
        Args:
            message: Description of the API error.
            status_code: HTTP status code if applicable.
            response_body: Raw response body for debugging.
            details: Additional context.
        """
        super().__init__(message, details)
        self.status_code = status_code
        self.response_body = response_body
    
    def to_dict(self) -> Dict[str, Any]:
        """Include status code in dictionary representation."""
        result = super().to_dict()
        if self.status_code:
            result["status_code"] = self.status_code
        return result


class RateLimitError(OpenAIClientError):
    """Raised when API rate limits are exceeded.
    
    Attributes:
        retry_after: Suggested wait time in seconds.
    """
    
    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize rate limit error.
        
        Args:
            message: Error description.
            retry_after: Seconds to wait before retrying.
            details: Additional context.
        """
        super().__init__(message, status_code=429, details=details)
        self.retry_after = retry_after


class AuthenticationError(OpenAIClientError):
    """Raised when API authentication fails."""
    
    def __init__(
        self,
        message: str = "Authentication failed - check API key",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize authentication error."""
        super().__init__(message, status_code=401, details=details)


class ResponseParseError(AIModuleError):
    """Raised when AI response cannot be parsed.
    
    Attributes:
        raw_response: The unparseable response content.
        parse_error: The underlying parsing exception message.
    """
    
    def __init__(
        self,
        message: str,
        raw_response: Optional[str] = None,
        parse_error: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize parse error.
        
        Args:
            message: Description of parsing failure.
            raw_response: The content that couldn't be parsed.
            parse_error: Original error message from parser.
            details: Additional context.
        """
        super().__init__(message, details)
        self.raw_response = raw_response
        self.parse_error = parse_error


class AnalysisError(AIModuleError):
    """Raised when cluster analysis fails."""
    
    def __init__(
        self,
        message: str,
        analysis_type: Optional[str] = None,
        cluster_context: Optional[Dict[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize analysis error.
        
        Args:
            message: Description of analysis failure.
            analysis_type: Type of analysis that failed.
            cluster_context: Relevant cluster state for debugging.
            details: Additional context.
        """
        super().__init__(message, details)
        self.analysis_type = analysis_type
        self.cluster_context = cluster_context


class CacheError(AIModuleError):
    """Raised when cache operations fail."""
    
    def __init__(
        self,
        message: str,
        operation: Optional[str] = None,
        cache_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize cache error.
        
        Args:
            message: Description of cache failure.
            operation: The cache operation that failed (get/set/delete).
            cache_key: The key involved in the failure.
            details: Additional context.
        """
        super().__init__(message, details)
        self.operation = operation
        self.cache_key = cache_key


class ConfigurationError(AIModuleError):
    """Raised when configuration is invalid or missing."""
    
    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        expected_type: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize configuration error.
        
        Args:
            message: Description of configuration problem.
            config_key: The problematic configuration key.
            expected_type: What type/format was expected.
            details: Additional context.
        """
        super().__init__(message, details)
        self.config_key = config_key
        self.expected_type = expected_type


class ValidationError(AIModuleError):
    """Raised when input validation fails."""
    
    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        constraints: Optional[Dict[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize validation error.
        
        Args:
            message: Description of validation failure.
            field: The field that failed validation.
            value: The invalid value (be careful with sensitive data).
            constraints: The validation constraints that weren't met.
            details: Additional context.
        """
        super().__init__(message, details)
        self.field = field
        self.value = value
        self.constraints = constraints
