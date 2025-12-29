"""Base classes and interfaces for AI components.

This module provides abstract base classes that define the interface
for AI-powered analysis components in the container orchestrator.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, TypeVar, Generic


class AnalysisType(Enum):
    """Types of analysis that can be performed."""
    
    PLACEMENT = "placement"
    ANOMALY = "anomaly"
    CAPACITY = "capacity"
    OPTIMIZATION = "optimization"
    WHATIF = "whatif"


class Severity(Enum):
    """Severity levels for recommendations and anomalies."""
    
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    
    def __lt__(self, other: "Severity") -> bool:
        """Enable severity comparison."""
        order = [self.INFO, self.LOW, self.MEDIUM, self.HIGH, self.CRITICAL]
        return order.index(self) < order.index(other)


@dataclass
class ResourceMetrics:
    """Container for resource utilization metrics.
    
    Attributes:
        cpu_cores: Number of CPU cores (can be fractional).
        memory_bytes: Memory in bytes.
        gpu_count: Number of GPU devices.
        storage_bytes: Storage in bytes.
        timestamp: When metrics were captured.
    """
    
    cpu_cores: float
    memory_bytes: int
    gpu_count: int = 0
    storage_bytes: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    @property
    def memory_gb(self) -> float:
        """Return memory in gigabytes."""
        return self.memory_bytes / (1024 ** 3)
    
    @property
    def storage_gb(self) -> float:
        """Return storage in gigabytes."""
        return self.storage_bytes / (1024 ** 3)
    
    def utilization_ratio(self, capacity: "ResourceMetrics") -> Dict[str, float]:
        """Calculate utilization ratios against capacity.
        
        Args:
            capacity: The total capacity to compare against.
            
        Returns:
            Dictionary with utilization ratios for each resource type.
        """
        ratios: Dict[str, float] = {}
        
        if capacity.cpu_cores > 0:
            ratios["cpu"] = self.cpu_cores / capacity.cpu_cores
        if capacity.memory_bytes > 0:
            ratios["memory"] = self.memory_bytes / capacity.memory_bytes
        if capacity.gpu_count > 0:
            ratios["gpu"] = self.gpu_count / capacity.gpu_count
        if capacity.storage_bytes > 0:
            ratios["storage"] = self.storage_bytes / capacity.storage_bytes
            
        return ratios


@dataclass
class Recommendation:
    """A single actionable recommendation.
    
    Attributes:
        id: Unique identifier for tracking.
        title: Short descriptive title.
        description: Detailed explanation.
        severity: Importance level.
        category: Type of recommendation.
        action: Suggested action to take.
        estimated_impact: Expected improvement metrics.
        metadata: Additional context-specific data.
    """
    
    id: str
    title: str
    description: str
    severity: Severity
    category: str
    action: str
    estimated_impact: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert recommendation to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "severity": self.severity.value,
            "category": self.category,
            "action": self.action,
            "estimated_impact": self.estimated_impact,
            "metadata": self.metadata,
        }


T = TypeVar("T")


@dataclass
class AnalysisResult(Generic[T]):
    """Container for analysis results.
    
    Attributes:
        analysis_type: The type of analysis performed.
        timestamp: When analysis was completed.
        success: Whether analysis completed successfully.
        data: The analysis-specific result data.
        recommendations: List of actionable recommendations.
        error: Error message if analysis failed.
        duration_ms: How long the analysis took.
    """
    
    analysis_type: AnalysisType
    timestamp: datetime
    success: bool
    data: Optional[T] = None
    recommendations: List[Recommendation] = field(default_factory=list)
    error: Optional[str] = None
    duration_ms: Optional[float] = None
    
    @classmethod
    def failure(
        cls,
        analysis_type: AnalysisType,
        error: str,
        duration_ms: Optional[float] = None,
    ) -> "AnalysisResult[T]":
        """Create a failed analysis result.
        
        Args:
            analysis_type: The type of analysis that failed.
            error: Description of what went wrong.
            duration_ms: How long before failure occurred.
            
        Returns:
            An AnalysisResult marked as failed.
        """
        return cls(
            analysis_type=analysis_type,
            timestamp=datetime.utcnow(),
            success=False,
            error=error,
            duration_ms=duration_ms,
        )


class BaseAnalyzer(ABC):
    """Abstract base class for AI analyzers.
    
    All analyzer implementations should inherit from this class
    and implement the required abstract methods.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the analyzer.
        
        Args:
            config: Optional configuration dictionary.
        """
        self.config = config or {}
        self._initialized = False
    
    @abstractmethod
    async def analyze(self, cluster_state: Dict[str, Any]) -> AnalysisResult:
        """Perform analysis on the cluster state.
        
        Args:
            cluster_state: Current state of the cluster.
            
        Returns:
            Analysis results with recommendations.
        """
        pass
    
    @abstractmethod
    def get_analysis_type(self) -> AnalysisType:
        """Return the type of analysis this analyzer performs."""
        pass
    
    async def initialize(self) -> None:
        """Perform any required async initialization.
        
        Override this method if your analyzer needs async setup.
        """
        self._initialized = True
    
    async def cleanup(self) -> None:
        """Cleanup resources when analyzer is no longer needed.
        
        Override this method if your analyzer needs cleanup.
        """
        self._initialized = False
    
    @property
    def is_initialized(self) -> bool:
        """Check if analyzer has been initialized."""
        return self._initialized
