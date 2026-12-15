"""FastMCP server `circuit-mcp` exposing physical simulation, limit checking, and web datasheet search."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from ..telemetry import span

from .limits import apply_risks_to_report, check_limits as _check_limits_impl
from .simulator import simulate_circuit as _simulate_circuit_impl
from .web_search import search_web_datasheet as _search_web_datasheet_impl

mcp = FastMCP(
    "circuit-mcp",
    instructions=(
        "Инструменты физического анализа электронных цепей: "
        "1) simulate_circuit — расчёт узловых напряжений, токов (мА) и мощности (мВт) по Netlist; "
        "2) check_limits — сверка с паспортными пределами и передача найденных рисков в отчёт; "
        "3) search_web_datasheet — безопасный поиск даташита в сети, если локальный RAG не дал ответа."
    ),
)


@mcp.tool(
    name="simulate_circuit",
    description=(
        "Вычисляет напряжения в узлах (В), токи в ветвях (мА) и рассеиваемую мощность (мВт) по Netlist, "
        "выявляет короткие замыкания и обрывы."
    ),
)
def simulate_circuit(netlist_json: dict[str, Any]) -> dict[str, Any]:
    return _simulate_circuit_impl(netlist_json)


@mcp.tool(
    name="check_limits",
    description=(
        "Сравнивает результаты simulate_circuit с паспортными пределами компонентов, выявляет перегрузку/КЗ/переполюсовку "
        "и формирует список рисков (short_circuit, overheating, unsafe_voltage) для передачи в диагностический отчёт."
    ),
)
def check_limits(
    sim_results: dict[str, Any],
    component_specs: dict[str, Any] | None = None,
    report_path: str | None = None,
) -> dict[str, Any]:
    return _check_limits_impl(sim_results, component_specs, report_path=report_path)


@mcp.tool(
    name="search_web_datasheet",
    description=(
        "Выполняет безопасный поиск параметров и распиновки компонента в сети, когда локальный RAG не нашёл даташит. "
        "Возвращает результаты в тегах <web_result> с URL-источниками."
    ),
)
async def search_web_datasheet(component_name: str, query_params: str = "") -> dict[str, Any]:
    return await _search_web_datasheet_impl(component_name, query_params)


def _unwrap_tool_result(raw: Any) -> dict[str, Any]:
    """Extract dict payload from FastMCP.call_tool / ClientSession.call_tool return values."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if hasattr(raw, "structuredContent") and isinstance(raw.structuredContent, dict):
        return raw.structuredContent
    blocks = raw.content if hasattr(raw, "content") else (raw[0] if isinstance(raw, tuple) else raw)
    if isinstance(blocks, (list, tuple)):
        for block in blocks:
            text = getattr(block, "text", None)
            if isinstance(text, str) and text.strip():
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
    raise TypeError(f"Unexpected MCP tool output format: {type(raw).__name__}")


async def call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke a registered tool through FastMCP's tool router and return its structured JSON dict."""
    tool = name if name in {"simulate_circuit", "check_limits", "search_web_datasheet"} else "unknown"
    metadata = {"argument_count": len(arguments)}
    for arg, key in (("netlist_json", "components"), ("sim_results", "component_states")):
        value = arguments.get(arg)
        if isinstance(value, dict) and isinstance(value.get(key), (dict, list)):
            metadata["component_count"] = len(value[key])
    with span("mcp", tool=tool, **metadata) as info:
        raw = await mcp.call_tool(name, arguments)
        result = _unwrap_tool_result(raw)
        status = result.get("status")
        if status in ("error", "blocked", "unavailable", "ok", "not_found", "anomalies_found", "incomplete"):
            info["result_status"] = status
            if status in ("error", "blocked", "unavailable"):
                info["outcome"] = status
        for key in ("component_states", "anomalies", "results", "short_circuits", "warnings"):
            if isinstance(result.get(key), (dict, list)):
                info[key + "_count"] = len(result[key])
        return result


__all__ = [
    "apply_risks_to_report",
    "call_mcp_tool",
    "check_limits",
    "mcp",
    "search_web_datasheet",
    "simulate_circuit",
]
