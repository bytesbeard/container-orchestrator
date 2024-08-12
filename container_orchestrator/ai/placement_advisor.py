"""AI-powered placement advisor using OpenAI for intelligent scheduling recommendations."""

import json
import os
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from ..models import Node, Pod, Cluster


class RecommendationType(Enum):
    """Types of placement recommendations."""
    POD_PLACEMENT = "pod_placement"
    NODE_SCALING = "node_scaling"
    RESOURCE_TUNING = "resource_tuning"
    REBALANCING = "rebalancing"
    FRAGMENTATION_FIX = "fragmentation_fix"


@dataclass
class PlacementRecommendation:
    """A recommendation from the AI placement advisor."""
    recommendation_type: RecommendationType
    title: str
    description: str
    priority: int  # 1-5, 5 being highest
    affected_nodes: list[str] = field(default_factory=list)
    affected_pods: list[str] = field(default_factory=list)
    estimated_improvement: Optional[float] = None  # Percentage improvement
    actions: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "type": self.recommendation_type.value,
            "title": self.title,
            "description": self.description,
            "priority": self.priority,
            "affected_nodes": self.affected_nodes,
            "affected_pods": self.affected_pods,
            "estimated_improvement": self.estimated_improvement,
            "actions": self.actions
        }


class PlacementAdvisor:
    """AI-powered advisor for optimal pod placement and cluster optimization."""
    
    SYSTEM_PROMPT = """You are an expert Kubernetes cluster optimizer. Your role is to analyze 
cluster state and provide actionable recommendations for improving resource utilization, 
bin-packing efficiency, and overall cluster health.

When analyzing clusters, consider:
1. Resource utilization patterns (CPU, memory, GPU)
2. Bin-packing efficiency - how well pods fill available node capacity
3. Resource fragmentation - scattered small gaps that can't fit new pods
4. Node pool balance - distribution of workloads across node types
5. Overcommitment risks - nodes running close to capacity limits

Provide specific, actionable recommendations with clear reasoning."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """Initialize the placement advisor.
        
        Args:
            api_key: OpenAI API key. If not provided, uses OPENAI_API_KEY env var.
            model: OpenAI model to use for analysis.
        """
        self.model = model
        self._client: Optional["OpenAI"] = None
        
        if OPENAI_AVAILABLE:
            key = api_key or os.getenv("OPENAI_API_KEY")
            if key:
                self._client = OpenAI(api_key=key)
    
    @property
    def is_available(self) -> bool:
        """Check if the AI advisor is available."""
        return self._client is not None
    
    def _build_cluster_summary(self, cluster: Cluster) -> str:
        """Build a text summary of cluster state for the AI."""
        lines = [
            f"Cluster: {cluster.name}",
            f"Total Nodes: {len(cluster.nodes)}",
            f"Total Pods: {sum(len(n.pods) for n in cluster.nodes)}",
            "",
            "=== NODE DETAILS ==="
        ]
        
        for node in cluster.nodes:
            cpu_util = (node.allocated_cpu / node.total_cpu * 100) if node.total_cpu > 0 else 0
            mem_util = (node.allocated_memory / node.total_memory * 100) if node.total_memory > 0 else 0
            gpu_util = (node.allocated_gpu / node.total_gpu * 100) if node.total_gpu > 0 else 0
            
            lines.append(f"\nNode: {node.name} (Pool: {node.node_pool})")
            lines.append(f"  Status: {node.status.value}")
            lines.append(f"  CPU: {node.allocated_cpu:.1f}/{node.total_cpu:.1f} cores ({cpu_util:.1f}% used)")
            lines.append(f"  Memory: {node.allocated_memory:.1f}/{node.total_memory:.1f} GB ({mem_util:.1f}% used)")
            if node.total_gpu > 0:
                lines.append(f"  GPU: {node.allocated_gpu}/{node.total_gpu} ({gpu_util:.1f}% used)")
            lines.append(f"  Pods ({len(node.pods)}):")
            
            for pod in node.pods:
                lines.append(f"    - {pod.name}: CPU={pod.cpu_request}, Mem={pod.memory_request}GB, Priority={pod.priority.value}")
        
        # Calculate cluster-wide metrics
        total_cpu = sum(n.total_cpu for n in cluster.nodes)
        total_mem = sum(n.total_memory for n in cluster.nodes)
        used_cpu = sum(n.allocated_cpu for n in cluster.nodes)
        used_mem = sum(n.allocated_memory for n in cluster.nodes)
        
        lines.append("\n=== CLUSTER SUMMARY ===")
        lines.append(f"Overall CPU Utilization: {used_cpu:.1f}/{total_cpu:.1f} cores ({used_cpu/total_cpu*100:.1f}%)")
        lines.append(f"Overall Memory Utilization: {used_mem:.1f}/{total_mem:.1f} GB ({used_mem/total_mem*100:.1f}%)")
        
        return "\n".join(lines)
    
    def _parse_ai_response(self, response_text: str) -> list[PlacementRecommendation]:
        """Parse AI response into structured recommendations."""
        recommendations = []
        
        try:
            # Try to parse as JSON first
            data = json.loads(response_text)
            if isinstance(data, list):
                for item in data:
                    rec = PlacementRecommendation(
                        recommendation_type=RecommendationType(item.get("type", "rebalancing")),
                        title=item.get("title", "Recommendation"),
                        description=item.get("description", ""),
                        priority=item.get("priority", 3),
                        affected_nodes=item.get("affected_nodes", []),
                        affected_pods=item.get("affected_pods", []),
                        estimated_improvement=item.get("estimated_improvement"),
                        actions=item.get("actions", [])
                    )
                    recommendations.append(rec)
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback: create a single recommendation from text
            recommendations.append(PlacementRecommendation(
                recommendation_type=RecommendationType.REBALANCING,
                title="AI Analysis Results",
                description=response_text,
                priority=3,
                actions=["Review the analysis above and take appropriate action"]
            ))
        
        return recommendations
    
    async def analyze_cluster(self, cluster: Cluster) -> list[PlacementRecommendation]:
        """Analyze cluster state and provide optimization recommendations.
        
        Args:
            cluster: The cluster to analyze.
            
        Returns:
            List of placement recommendations.
        """
        if not self.is_available:
            return self._generate_fallback_recommendations(cluster)
        
        cluster_summary = self._build_cluster_summary(cluster)
        
        user_prompt = f"""Analyze this Kubernetes cluster and provide optimization recommendations.

Cluster State:
{cluster_summary}

Provide your response as a JSON array with recommendations in this format:
[
  {{
    "type": "pod_placement|node_scaling|resource_tuning|rebalancing|fragmentation_fix",
    "title": "Short title",
    "description": "Detailed explanation",
    "priority": 1-5,
    "affected_nodes": ["node-names"],
    "affected_pods": ["pod-names"],
    "estimated_improvement": 0-100 (percentage, optional),
    "actions": ["Specific action steps"]
  }}
]

Focus on the most impactful optimizations first."""

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            return self._parse_ai_response(response.choices[0].message.content)
        except Exception as e:
            # Log error and return fallback recommendations
            print(f"AI analysis failed: {e}")
            return self._generate_fallback_recommendations(cluster)
    
    def _generate_fallback_recommendations(self, cluster: Cluster) -> list[PlacementRecommendation]:
        """Generate basic recommendations without AI when unavailable."""
        recommendations = []
        
        # Check for underutilized nodes
        for node in cluster.nodes:
            cpu_util = node.allocated_cpu / node.total_cpu if node.total_cpu > 0 else 0
            mem_util = node.allocated_memory / node.total_memory if node.total_memory > 0 else 0
            
            if cpu_util < 0.3 and mem_util < 0.3:
                recommendations.append(PlacementRecommendation(
                    recommendation_type=RecommendationType.NODE_SCALING,
                    title=f"Underutilized node: {node.name}",
                    description=f"Node {node.name} is only using {cpu_util*100:.1f}% CPU and {mem_util*100:.1f}% memory.",
                    priority=3,
                    affected_nodes=[node.name],
                    estimated_improvement=20.0,
                    actions=[
                        "Consider migrating pods to other nodes",
                        "Evaluate if this node can be removed from the cluster"
                    ]
                ))
            elif cpu_util > 0.85 or mem_util > 0.85:
                recommendations.append(PlacementRecommendation(
                    recommendation_type=RecommendationType.REBALANCING,
                    title=f"High utilization on: {node.name}",
                    description=f"Node {node.name} is at {cpu_util*100:.1f}% CPU and {mem_util*100:.1f}% memory.",
                    priority=4,
                    affected_nodes=[node.name],
                    actions=[
                        "Consider moving some pods to less utilized nodes",
                        "Add more capacity if this is a consistent pattern"
                    ]
                ))
        
        if not recommendations:
            recommendations.append(PlacementRecommendation(
                recommendation_type=RecommendationType.REBALANCING,
                title="Cluster appears healthy",
                description="No immediate optimization opportunities detected.",
                priority=1,
                actions=["Continue monitoring cluster metrics"]
            ))
        
        return recommendations
    
    async def suggest_pod_placement(
        self, 
        cluster: Cluster, 
        pod: Pod
    ) -> list[tuple[str, float]]:
        """Suggest optimal nodes for placing a new pod.
        
        Args:
            cluster: Current cluster state.
            pod: Pod to be placed.
            
        Returns:
            List of (node_name, score) tuples, sorted by score descending.
        """
        scores = []
        
        for node in cluster.nodes:
            if not node.can_fit_pod(pod):
                continue
            
            # Calculate a placement score based on bin-packing efficiency
            # Higher score = better placement
            remaining_cpu = node.total_cpu - node.allocated_cpu - pod.cpu_request
            remaining_mem = node.total_memory - node.allocated_memory - pod.memory_request
            
            # Prefer nodes where the pod fits snugly (less waste)
            cpu_efficiency = 1 - (remaining_cpu / node.total_cpu)
            mem_efficiency = 1 - (remaining_mem / node.total_memory)
            
            # Balance between resource types
            balance_penalty = abs(cpu_efficiency - mem_efficiency)
            
            score = (cpu_efficiency + mem_efficiency) / 2 - balance_penalty * 0.2
            scores.append((node.name, score))
        
        return sorted(scores, key=lambda x: x[1], reverse=True)
