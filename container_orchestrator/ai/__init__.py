"""AI module for intelligent pod placement and cluster analysis."""

from .base import AIConfig, AIProviderType, BaseAIService, RetryPolicy, AIMetrics
from .client import AIClient, AIClientError, RateLimitError, AuthenticationError
from .cache import AdvisorCache
from .prompts import PromptBuilder
from .response_parser import ResponseParser, ParseError
from .placement_advisor import PlacementAdvisor, PlacementRecommendation, SchedulingStrategy

__all__ = [
    # Base classes
    "AIConfig",
    "AIProviderType",
    "BaseAIService",
    "RetryPolicy",
    "AIMetrics",
    # Client
    "AIClient",
    "AIClientError",
    "RateLimitError",
    "AuthenticationError",
    # Cache
    "AdvisorCache",
    # Prompts
    "PromptBuilder",
    # Parser
    "ResponseParser",
    "ParseError",
    # Advisor
    "PlacementAdvisor",
    "PlacementRecommendation",
    "SchedulingStrategy",
]
