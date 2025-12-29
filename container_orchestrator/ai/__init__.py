"""AI-powered analysis module for container orchestration.

This module provides intelligent analysis and recommendations for
Kubernetes cluster optimization, including:

- Placement Advisory: AI-powered pod placement suggestions
- Anomaly Detection: Identification of resource inefficiencies
- Capacity Planning: Forecasting and scaling recommendations
- What-If Analysis: Simulation of deployment scenarios

Example Usage:
    >>> from container_orchestrator.ai import PlacementAdvisor, OpenAIClient
    >>> 
    >>> client = OpenAIClient(api_key="your-key")
    >>> advisor = PlacementAdvisor(client=client)
    >>> 
    >>> cluster_state = {"nodes": [...], "pods": [...]}
    >>> result = await advisor.analyze(cluster_state)
    >>> 
    >>> for rec in result.recommendations:
    ...     print(f"{rec.severity}: {rec.title}")

Configuration:
    The module can be configured via environment variables:
    
    - OPENAI_API_KEY: Your OpenAI API key
    - AI_CACHE_TTL: Cache time-to-live in seconds (default: 300)
    - AI_MODEL: OpenAI model to use (default: gpt-4)
"""

from container_orchestrator.ai.base import (
    AnalysisResult,
    AnalysisType,
    BaseAnalyzer,
    Recommendation,
    ResourceMetrics,
    Severity,
)
from container_orchestrator.ai.cache import ResponseCache
from container_orchestrator.ai.client import OpenAIClient
from container_orchestrator.ai.exceptions import (
    AIModuleError,
    AnalysisError,
    AuthenticationError,
    CacheError,
    ConfigurationError,
    OpenAIClientError,
    RateLimitError,
    ResponseParseError,
    ValidationError,
)
from container_orchestrator.ai.placement_advisor import PlacementAdvisor
from container_orchestrator.ai.prompts import PromptBuilder
from container_orchestrator.ai.response_parser import ResponseParser

__version__ = "0.1.0"

__all__ = [
    # Core classes
    "PlacementAdvisor",
    "OpenAIClient",
    "ResponseParser",
    "PromptBuilder",
    "ResponseCache",
    # Base types
    "BaseAnalyzer",
    "AnalysisResult",
    "AnalysisType",
    "Recommendation",
    "ResourceMetrics",
    "Severity",
    # Exceptions
    "AIModuleError",
    "AnalysisError",
    "AuthenticationError",
    "CacheError",
    "ConfigurationError",
    "OpenAIClientError",
    "RateLimitError",
    "ResponseParseError",
    "ValidationError",
]


def get_version() -> str:
    """Return the current version of the AI module."""
    return __version__
