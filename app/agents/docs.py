"""Docs & Simulation Agent: queries local RAG + `circuit-mcp` FastMCP server -> 03_specs_and_sim.json."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any

from . import safety
from ..mcp.limits import KNOWN_COMPONENT_SPECS, apply_risks_to_report
from ..mcp.server import call_mcp_tool
from ..rag.index import rag_search
from ..schemas import DiagnosticReport, Evidence, Netlist
from ..storage import write_model
from ..telemetry import report_stage

# Read 02_netlist.json and write 03_specs_and_sim.json in the turn directory.
# An adapter that sends evidence to a model must inspect it first.
DocsAgent = Callable[[Path], Awaitable[None]]

Search = Callable[..., list[dict]]


def component_label(comp_type: str) -> str:
    labels = {
        "resistor": "резистор",
        "led": "светодиод",
        "diode": "диод",
        "electrolytic_capacitor": "электролитический конденсатор",
        "capacitor": "конденсатор",
        "bc547": "транзистор BC547",
        "bc548": "транзистор BC548",
        "2n2222": "транзистор 2N2222",
        "2n3904": "транзистор 2N3904",
        "lm7805": "стабилизатор LM7805",
        "lm317": "стабилизатор LM317",
        "ams1117": "стабилизатор AMS1117",
        "ne555": "таймер NE555",
        "lm358": "ОУ LM358",
        "atmega328p": "МК ATmega328P",
        "wire": "перемычка",
        "dc_source": "источник питания",
    }
    return labels.get(comp_type, comp_type)


def _format_summary(
    netlist: Netlist,
    sim: dict[str, Any],
    limits: dict[str, Any],
    evidence: list[Evidence],
    missing_components: list[tuple[str, str]],
) -> str:
    parts: list[str] = []
    anomalies = limits.get("anomalies") or []
    states = sim.get("component_states") or {}
    warnings = list(sim.get("warnings") or [])
    if not any(len(net.pins) >= 2 for net in netlist.nets):
        warnings.append("Соединения между выводами не установлены. Нужен снимок, на котором видны контакты и шины.")
    for comp in netlist.components:
        if comp.type == "dc_source" and "voltage_v" not in comp.params:
            warnings.append(f"Для источника {comp.id} не указано напряжение.")
        if (states.get(comp.id) or {}).get("mode") == "unknown_ic":
            warnings.append(f"Для {comp.id} нет электрической модели.")
    if sim.get("solver_mode") == "analytical_fallback":
        warnings.append("Узловой расчёт не сошёлся.")
    limited = bool(warnings) or sim.get("status") != "ok"
    if anomalies:
        parts.append(
            "Выявлены проблемы схемы: "
            + " ".join(str(item.get("details") or "") for item in anomalies if item.get("details"))
        )
    elif not limited and not limits.get("missing_specs"):
        parts.append("По расчётной модели превышений проверенных пределов не обнаружено.")
    if limited:
        parts.append("Данных для достоверного расчёта всей цепи недостаточно. " + " ".join(warnings))

    # Compact electrical metrics block for engineer/student transparency
    comp_states = sim.get("component_states") or {}
    metric_bits: list[str] = []
    for comp in netlist.components:
        state = comp_states.get(comp.id) or {}
        ctype = comp.type
        if ctype in {"wire", "jumper", "breadboard"}:
            continue
        if ctype == "dc_source":
            v_val = state.get("terminal_voltage_v", comp.params.get("voltage_v"))
            i_val = state.get("current_ma")
            if v_val is not None:
                metric_bits.append(f"{comp.id} ({component_label(ctype)}): {v_val} В, {i_val} мА")
        elif "current_ma" in state:
            v_drop = state.get("voltage_drop_v")
            p_mw = state.get("power_mw")
            i_ma = state.get("current_ma")
            piece = f"{comp.id} ({component_label(ctype)}): I={i_ma} мА"
            if v_drop is not None:
                piece += f", U={v_drop} В"
            if p_mw is not None:
                piece += f", P={p_mw} мВт"
            metric_bits.append(piece)

    solver_mode = sim.get("solver_mode", "nodal_mna")
    if metric_bits and not limited and not sim.get("short_circuits"):
        parts.append(f"Расчёт цепи ({solver_mode}): " + "; ".join(metric_bits) + ".")

    if missing_components:
        names = ", ".join(f"{cid} ({ctype})" for cid, ctype in missing_components)
        parts.append(
            f"Для {names} не удалось найти подтверждённые паспортные пределы."
        )
    elif not evidence and not anomalies:
        parts.append("Справочные данные по компонентам в локальной базе не найдены.")

    return "\n\n".join(parts)


async def docs_agent(
    turn: Path,
    *,
    search: Search = rag_search,
    allow_web_search: bool = True,
) -> None:
    """Analyze `02_netlist.json` via local RAG and `circuit-mcp` tools, writing `03_specs_and_sim.json`."""
    from ..orchestrator import agent_deadline
    from ..rag.evidence import GENERIC_QUERIES, SKIPPED_TYPES, lookup

    netlist = Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())

    # 1. Local RAG evidence lookup (exact file + page references)
    evidence = await lookup(netlist, search)

    matched_sources_text = " ".join(item.source.casefold() for item in evidence)

    # Identify active/specific components missing from local RAG and check web fallback via FastMCP
    missing_for_web: list[tuple[str, str]] = []
    seen_types: set[str] = set()
    for comp in netlist.components:
        ctype = comp.type.casefold()
        if ctype in SKIPPED_TYPES or ctype in GENERIC_QUERIES or ctype in seen_types:
            continue
        seen_types.add(ctype)
        in_rag = ctype in matched_sources_text
        if not in_rag:
            missing_for_web.append((comp.id, comp.type))

    still_missing: list[tuple[str, str]] = []
    if allow_web_search and missing_for_web:
        for cid, ctype in missing_for_web:
            deadline = agent_deadline.get()
            if deadline is not None and (deadline - monotonic()) < 3.0:
                still_missing.append((cid, ctype))
                continue
            try:
                report_stage("web_search")
                web_res = await asyncio.wait_for(
                    call_mcp_tool(
                        "search_web_datasheet",
                        {
                            "component_name": ctype,
                            "query_params": "absolute maximum ratings pinout",
                        },
                    ),
                    timeout=3.5,
                )
            except (TimeoutError, Exception):
                web_res = {"found": False, "results": []}

            if web_res.get("found") and web_res.get("results"):
                for item in web_res["results"][:1]:
                    url = str(item.get("url") or "")
                    snippet = str(item.get("snippet") or item.get("title") or "").strip()
                    if url and snippet:
                        evidence.append(Evidence(kind="web", text=snippet[:500], source=url))
            elif ctype not in KNOWN_COMPONENT_SPECS:
                still_missing.append((cid, ctype))
    else:
        for cid, ctype in missing_for_web:
            if ctype not in KNOWN_COMPONENT_SPECS:
                still_missing.append((cid, ctype))

    # 2. FastMCP physical simulation & limits checking
    report_stage("simulation")
    sim_results = await call_mcp_tool("simulate_circuit", {"netlist_json": netlist.model_dump()})
    if not safety.safe_data(sim_results):
        raise ValueError("Unsafe simulation output")
    component_specs: dict[str, Any] = {}
    for comp in netlist.components:
        ctype = comp.type.casefold()
        if ctype in KNOWN_COMPONENT_SPECS:
            component_specs[comp.id] = dict(KNOWN_COMPONENT_SPECS[ctype])

    limit_results = await call_mcp_tool(
        "check_limits",
        {"sim_results": sim_results, "component_specs": component_specs},
    )

    if not safety.safe_data(limit_results):
        raise ValueError("Unsafe limits output")
    summary = _format_summary(netlist, sim_results, limit_results, evidence, still_missing)
    report = DiagnosticReport(summary=summary, evidence=evidence, risks=[])
    report = apply_risks_to_report(report, limit_results)
    write_model(turn / "03_specs_and_sim.json", report)


def eval_factory(_case: object, *, search: Search = rag_search, allow_web_search: bool = True) -> DocsAgent:
    """Adapter factory for `python -m evaluation.run --docs app.agents.docs:eval_factory`."""
    return partial(docs_agent, search=search, allow_web_search=allow_web_search)
