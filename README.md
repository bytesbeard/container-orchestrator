# container-orchestrator

An intelligent Kubernetes bin-packing visualizer that uses AI to optimize pod placement and resource allocation across cluster nodes

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Features

- Real-time 3D visualization of node resource utilization showing CPU, memory, and GPU as stackable bins with color-coded pod allocations
- AI-powered placement advisor using OpenAI to analyze cluster state and suggest optimal scheduling strategies, node pool adjustments, and resource request tuning
- Historical tracking with SQLite storing cluster snapshots, enabling trend analysis of packing efficiency, resource waste patterns, and capacity planning forecasts
- Interactive what-if simulator allowing users to test pod deployments before applying them, with instant visualization of bin-packing impact
- Automated anomaly detection that identifies resource fragmentation hotspots, overcommitted nodes, and scheduling inefficiencies with actionable remediation steps
