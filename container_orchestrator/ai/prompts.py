"""Prompt templates for AI-powered analysis."""

CLUSTER_ANALYSIS_SYSTEM = """You are an expert Kubernetes cluster optimizer specializing in 
bin-packing algorithms and resource management. Your goal is to maximize cluster efficiency 
while maintaining reliability and performance.

Key metrics to optimize:
- Bin-packing efficiency: How well pods fill available node capacity
- Resource balance: Even distribution of CPU vs memory utilization
- Fragmentation: Minimizing unusable resource gaps
- Cost efficiency: Maximizing workload per dollar spent

Always provide specific, actionable recommendations."""

ANOMALY_DETECTION_SYSTEM = """You are a Kubernetes anomaly detection specialist. Your role is to 
identify unusual patterns in cluster resource utilization that may indicate:
- Resource leaks or runaway processes
- Misconfigured resource requests/limits
- Scheduling inefficiencies
- Capacity planning issues
- Security concerns

Be precise about severity and provide clear remediation steps."""

CAPACITY_PLANNING_PROMPT = """Based on the historical cluster data provided, analyze trends and provide:
1. Growth projections for the next 30/60/90 days
2. Recommended node pool adjustments
3. Cost optimization opportunities
4. Risk assessment for current trajectory

Consider seasonality, growth patterns, and resource efficiency trends."""

POD_PLACEMENT_PROMPT = """Given the current cluster state and the pod to be scheduled, recommend 
the optimal placement considering:
1. Resource fit (CPU, memory, GPU requirements)
2. Bin-packing efficiency (minimize fragmentation)
3. Anti-affinity rules and pod spreading
4. Node pool characteristics
5. Failure domain distribution

Rank nodes by suitability and explain your reasoning."""

RESOURCE_TUNING_PROMPT = """Analyze the resource requests and limits for the pods in this cluster.
Identify opportunities to:
1. Right-size over-provisioned pods
2. Increase limits for resource-starved pods  
3. Improve request-to-usage ratios
4. Optimize for cost without sacrificing reliability

Provide specific before/after recommendations."""


def format_cluster_for_analysis(cluster_data: dict) -> str:
    """Format cluster data for AI analysis."""
    lines = []
    
    lines.append(f"Cluster: {cluster_data.get('name', 'unknown')}")
    lines.append(f"Timestamp: {cluster_data.get('timestamp', 'unknown')}")
    lines.append("")
    
    nodes = cluster_data.get('nodes', [])
    lines.append(f"Total Nodes: {len(nodes)}")
    
    for node in nodes:
        lines.append(f"\n--- {node['name']} ---")
        lines.append(f"Pool: {node.get('node_pool', 'default')}")
        lines.append(f"CPU: {node.get('allocated_cpu', 0)}/{node.get('total_cpu', 0)} cores")
        lines.append(f"Memory: {node.get('allocated_memory', 0)}/{node.get('total_memory', 0)} GB")
        lines.append(f"GPU: {node.get('allocated_gpu', 0)}/{node.get('total_gpu', 0)}")
        lines.append(f"Pods: {len(node.get('pods', []))}")
    
    return "\n".join(lines)


def format_pod_for_placement(pod_data: dict) -> str:
    """Format pod data for placement analysis."""
    return f"""Pod to place:
  Name: {pod_data.get('name', 'unknown')}
  Namespace: {pod_data.get('namespace', 'default')}
  CPU Request: {pod_data.get('cpu_request', 0)} cores
  Memory Request: {pod_data.get('memory_request', 0)} GB
  GPU Request: {pod_data.get('gpu_request', 0)}
  Priority: {pod_data.get('priority', 'normal')}
  Labels: {pod_data.get('labels', {})}"""
