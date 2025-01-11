"""AI module for intelligent placement advice and optimization.

This module provides AI-powered analysis of Kubernetes cluster state
to suggest optimal pod placement strategies and resource allocation.
"""

from .client import AIClient, AIResponse, AIClientError
from .placement_advisor import PlacementAdvisor, PlacementRecommendation
from .prompts import PromptBuilder
from .response_parser import ResponseParser, ParseError
from .cache import ResponseCache, get_cache

__all__ = [
    # Client
    "AIClient",
    "AIResponse",
    "AIClientError",
    # Advisor
    "PlacementAdvisor",
    "PlacementRecommendation",
    # Utilities
    "PromptBuilder",
    "ResponseParser",
    "ParseError",
    # Cache
    "ResponseCache",
    "get_cache",
]
