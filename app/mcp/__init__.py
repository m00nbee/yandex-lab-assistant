"""Circuit analysis & datasheet web fallback FastMCP server (`circuit-mcp`)."""

from .limits import KNOWN_COMPONENT_SPECS, apply_risks_to_report
from .server import call_mcp_tool, check_limits, mcp, search_web_datasheet, simulate_circuit

__all__ = [
    "KNOWN_COMPONENT_SPECS",
    "apply_risks_to_report",
    "call_mcp_tool",
    "check_limits",
    "mcp",
    "search_web_datasheet",
    "simulate_circuit",
]
