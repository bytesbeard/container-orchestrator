"""Utilities for parsing and validating AI responses."""

import json
import re
from typing import Dict, Any, List, Optional, TypeVar, Type
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

T = TypeVar('T')


class ParseError(Exception):
    """Raised when response parsing fails."""
    pass


@dataclass
class PlacementSuggestion:
    """A single pod placement suggestion."""
    pod_name: str
    recommended_node: str
    reasoning: str
    confidence: float
    alternatives: List[str]


@dataclass
class ResourceTuning:
    """Resource request/limit tuning suggestion."""
    pod_name: str
    resource_type: str  # cpu, memory, gpu
    current_request: str
    suggested_request: str
    current_limit: Optional[str]
    suggested_limit: Optional[str]
    reasoning: str


@dataclass
class SchedulingStrategy:
    """Overall scheduling strategy recommendation."""
    strategy_name: str
    description: str
    expected_improvement: str
    implementation_steps: List[str]
    risks: List[str]


@dataclass
class AdvisorResponse:
    """Complete parsed response from placement advisor."""
    summary: str
    placement_suggestions: List[PlacementSuggestion]
    resource_tuning: List[ResourceTuning]
    strategies: List[SchedulingStrategy]
    anomalies: List[Dict[str, Any]]
    raw_response: str


def extract_json_block(text: str) -> Optional[str]:
    """Extract JSON block from text that may contain markdown formatting.
    
    Args:
        text: Raw text potentially containing JSON.
        
    Returns:
        Extracted JSON string or None if not found.
    """
    # Try to find JSON in code blocks
    patterns = [
        r'```json\s*([\s\S]*?)```',
        r'```\s*([\s\S]*?)```',
        r'\{[\s\S]*\}'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1) if '```' in pattern else match.group(0)
            candidate = candidate.strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue
    
    return None


def parse_json_response(text: str) -> Dict[str, Any]:
    """Parse JSON from AI response text.
    
    Args:
        text: Raw response text from AI.
        
    Returns:
        Parsed JSON as dictionary.
        
    Raises:
        ParseError: If JSON cannot be extracted or parsed.
    """
    # First try direct parsing
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try to extract JSON block
    json_str = extract_json_block(text)
    if json_str:
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ParseError(f"Found JSON block but failed to parse: {e}")
    
    raise ParseError("Could not find valid JSON in response")


def parse_placement_suggestion(data: Dict[str, Any]) -> PlacementSuggestion:
    """Parse a single placement suggestion from dict."""
    return PlacementSuggestion(
        pod_name=data.get("pod_name", "unknown"),
        recommended_node=data.get("recommended_node", ""),
        reasoning=data.get("reasoning", ""),
        confidence=float(data.get("confidence", 0.5)),
        alternatives=data.get("alternatives", [])
    )


def parse_resource_tuning(data: Dict[str, Any]) -> ResourceTuning:
    """Parse a resource tuning suggestion from dict."""
    return ResourceTuning(
        pod_name=data.get("pod_name", "unknown"),
        resource_type=data.get("resource_type", "cpu"),
        current_request=data.get("current_request", ""),
        suggested_request=data.get("suggested_request", ""),
        current_limit=data.get("current_limit"),
        suggested_limit=data.get("suggested_limit"),
        reasoning=data.get("reasoning", "")
    )


def parse_scheduling_strategy(data: Dict[str, Any]) -> SchedulingStrategy:
    """Parse a scheduling strategy from dict."""
    return SchedulingStrategy(
        strategy_name=data.get("strategy_name", "unknown"),
        description=data.get("description", ""),
        expected_improvement=data.get("expected_improvement", ""),
        implementation_steps=data.get("implementation_steps", []),
        risks=data.get("risks", [])
    )


def parse_advisor_response(raw_response: str) -> AdvisorResponse:
    """Parse a complete advisor response.
    
    Args:
        raw_response: Raw text response from AI.
        
    Returns:
        Parsed AdvisorResponse object.
        
    Raises:
        ParseError: If response cannot be parsed.
    """
    try:
        data = parse_json_response(raw_response)
    except ParseError:
        # If JSON parsing fails, return a minimal response
        logger.warning("Could not parse JSON from response, returning raw text")
        return AdvisorResponse(
            summary=raw_response[:500] + "..." if len(raw_response) > 500 else raw_response,
            placement_suggestions=[],
            resource_tuning=[],
            strategies=[],
            anomalies=[],
            raw_response=raw_response
        )
    
    placement_suggestions = [
        parse_placement_suggestion(p)
        for p in data.get("placement_suggestions", [])
    ]
    
    resource_tuning = [
        parse_resource_tuning(r)
        for r in data.get("resource_tuning", [])
    ]
    
    strategies = [
        parse_scheduling_strategy(s)
        for s in data.get("strategies", [])
    ]
    
    return AdvisorResponse(
        summary=data.get("summary", ""),
        placement_suggestions=placement_suggestions,
        resource_tuning=resource_tuning,
        strategies=strategies,
        anomalies=data.get("anomalies", []),
        raw_response=raw_response
    )
