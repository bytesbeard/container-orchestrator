"""AI module for intelligent placement optimization."""

from .client import (
    AIClient,
    AIClientError,
    AIConnectionError,
    AIRateLimitError,
    AIResponseError
)
from .placement_advisor import (
    PlacementAdvisor,
    PlacementAnalysis,
    PlacementRecommendation,
    RecommendationPriority
)
from .prompts import PromptBuilder
from .response_parser import ResponseParser, ParseError

__all__ = [
    # Client
    "AIClient",
    "AIClientError",
    "AIConnectionError",
    "AIRateLimitError",
    "AIResponseError",
    # Advisor
    "PlacementAdvisor",
    "PlacementAnalysis",
    "PlacementRecommendation",
    "RecommendationPriority",
    # Utilities
    "PromptBuilder",
    "ResponseParser",
    "ParseError",
]
