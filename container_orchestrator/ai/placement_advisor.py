"""AI-powered placement advisor for Kubernetes pod scheduling optimization."""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from .client import AIClient, AIClientError
from .prompts import PromptBuilder
from .response_parser import ResponseParser, ParseError

logger = logging.getLogger(__name__)


class RecommendationPriority(Enum):
    """Priority levels for placement recommendations."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class PlacementRecommendation:
    """A single placement recommendation from the AI advisor."""
    title: str
    description: str
    priority: RecommendationPriority
    action_type: str  # e.g., "reschedule", "scale", "resize", "rebalance"
    affected_pods: list[str] = field(default_factory=list)
    affected_nodes: list[str] = field(default_factory=list)
    estimated_improvement: Optional[dict] = None
    implementation_steps: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert recommendation to dictionary."""
        return {
            "title": self.title,
            "description": self.description,
            "priority": self.priority.value,
            "action_type": self.action_type,
            "affected_pods": self.affected_pods,
            "affected_nodes": self.affected_nodes,
            "estimated_improvement": self.estimated_improvement,
            "implementation_steps": self.implementation_steps
        }


@dataclass
class PlacementAnalysis:
    """Complete analysis result from the placement advisor."""
    cluster_health_score: float  # 0-100
    packing_efficiency: float  # 0-100
    fragmentation_score: float  # 0-100 (lower is better)
    recommendations: list[PlacementRecommendation] = field(default_factory=list)
    summary: str = ""
    raw_response: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert analysis to dictionary."""
        return {
            "cluster_health_score": self.cluster_health_score,
            "packing_efficiency": self.packing_efficiency,
            "fragmentation_score": self.fragmentation_score,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "summary": self.summary
        }


class PlacementAdvisor:
    """AI-powered advisor for optimizing Kubernetes pod placement."""
    
    def __init__(
        self,
        client: Optional[AIClient] = None,
        temperature: float = 0.3,
        max_tokens: int = 3000
    ):
        self._client = client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_builder = PromptBuilder()
        self.response_parser = ResponseParser()
    
    @property
    def client(self) -> AIClient:
        """Lazy initialization of AI client."""
        if self._client is None:
            self._client = AIClient.get_instance()
        return self._client
    
    async def analyze_cluster_async(
        self,
        nodes: list[dict],
        pods: list[dict],
        constraints: Optional[dict] = None
    ) -> PlacementAnalysis:
        """Analyze cluster state and provide placement recommendations asynchronously."""
        logger.info(f"Analyzing cluster with {len(nodes)} nodes and {len(pods)} pods")
        
        # Build the analysis prompt
        messages = self.prompt_builder.build_placement_analysis_prompt(
            nodes=nodes,
            pods=pods,
            constraints=constraints
        )
        
        try:
            # Get AI response
            response = await self.client.chat_completion_async(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            # Parse the response
            analysis = self._parse_analysis_response(response)
            analysis.raw_response = response
            
            logger.info(
                f"Analysis complete: health={analysis.cluster_health_score:.1f}, "
                f"efficiency={analysis.packing_efficiency:.1f}%, "
                f"recommendations={len(analysis.recommendations)}"
            )
            
            return analysis
            
        except AIClientError as e:
            logger.error(f"AI client error during analysis: {e}")
            raise
        except ParseError as e:
            logger.error(f"Failed to parse AI response: {e}")
            raise
    
    def analyze_cluster_sync(
        self,
        nodes: list[dict],
        pods: list[dict],
        constraints: Optional[dict] = None
    ) -> PlacementAnalysis:
        """Analyze cluster state synchronously."""
        return asyncio.run(
            self.analyze_cluster_async(nodes, pods, constraints)
        )
    
    async def suggest_pod_placement_async(
        self,
        pod_spec: dict,
        nodes: list[dict],
        existing_pods: list[dict]
    ) -> list[dict]:
        """Suggest optimal nodes for placing a new pod."""
        logger.info(f"Finding placement for pod: {pod_spec.get('name', 'unnamed')}")
        
        messages = self.prompt_builder.build_pod_placement_prompt(
            pod_spec=pod_spec,
            nodes=nodes,
            existing_pods=existing_pods
        )
        
        try:
            response = await self.client.chat_completion_async(
                messages=messages,
                temperature=0.2,  # Lower temperature for more deterministic placement
                max_tokens=1500
            )
            
            suggestions = self.response_parser.parse_placement_suggestions(response)
            logger.info(f"Generated {len(suggestions)} placement suggestions")
            
            return suggestions
            
        except (AIClientError, ParseError) as e:
            logger.error(f"Error generating placement suggestions: {e}")
            raise
    
    async def evaluate_what_if_async(
        self,
        current_state: dict,
        proposed_changes: list[dict]
    ) -> dict:
        """Evaluate the impact of proposed changes to cluster state."""
        logger.info(f"Evaluating {len(proposed_changes)} proposed changes")
        
        messages = self.prompt_builder.build_what_if_prompt(
            current_state=current_state,
            proposed_changes=proposed_changes
        )
        
        try:
            response = await self.client.chat_completion_async(
                messages=messages,
                temperature=0.3,
                max_tokens=2000
            )
            
            evaluation = self.response_parser.parse_what_if_evaluation(response)
            return evaluation
            
        except (AIClientError, ParseError) as e:
            logger.error(f"Error evaluating what-if scenario: {e}")
            raise
    
    def _parse_analysis_response(self, response: str) -> PlacementAnalysis:
        """Parse AI response into PlacementAnalysis object."""
        parsed = self.response_parser.parse_cluster_analysis(response)
        
        recommendations = []
        for rec_data in parsed.get("recommendations", []):
            try:
                priority = RecommendationPriority(rec_data.get("priority", "medium"))
            except ValueError:
                priority = RecommendationPriority.MEDIUM
            
            recommendation = PlacementRecommendation(
                title=rec_data.get("title", "Untitled"),
                description=rec_data.get("description", ""),
                priority=priority,
                action_type=rec_data.get("action_type", "unknown"),
                affected_pods=rec_data.get("affected_pods", []),
                affected_nodes=rec_data.get("affected_nodes", []),
                estimated_improvement=rec_data.get("estimated_improvement"),
                implementation_steps=rec_data.get("implementation_steps", [])
            )
            recommendations.append(recommendation)
        
        return PlacementAnalysis(
            cluster_health_score=parsed.get("cluster_health_score", 0.0),
            packing_efficiency=parsed.get("packing_efficiency", 0.0),
            fragmentation_score=parsed.get("fragmentation_score", 100.0),
            recommendations=recommendations,
            summary=parsed.get("summary", "")
        )
