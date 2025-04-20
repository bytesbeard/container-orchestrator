"""Custom exceptions for the AI module."""


class AIModuleError(Exception):
    """Base exception for AI module errors."""
    pass


class APIConnectionError(AIModuleError):
    """Raised when unable to connect to the AI API."""
    
    def __init__(self, message: str = "Failed to connect to AI API", original_error: Exception = None):
        self.original_error = original_error
        super().__init__(message)


class APIRateLimitError(AIModuleError):
    """Raised when API rate limit is exceeded."""
    
    def __init__(self, retry_after: int = None):
        self.retry_after = retry_after
        message = "API rate limit exceeded"
        if retry_after:
            message += f", retry after {retry_after} seconds"
        super().__init__(message)


class APIResponseError(AIModuleError):
    """Raised when API returns an invalid or unexpected response."""
    
    def __init__(self, message: str = "Invalid API response", status_code: int = None):
        self.status_code = status_code
        super().__init__(message)


class CacheError(AIModuleError):
    """Raised when cache operations fail."""
    pass


class ParsingError(AIModuleError):
    """Raised when response parsing fails."""
    
    def __init__(self, message: str = "Failed to parse response", raw_response: str = None):
        self.raw_response = raw_response
        super().__init__(message)


class ConfigurationError(AIModuleError):
    """Raised when configuration is invalid or missing."""
    pass
