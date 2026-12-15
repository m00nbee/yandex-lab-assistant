"""Turn RAG hits into Evidence for 03_specs_and_sim.json."""

import asyncio
from collections.abc import Callable
from pathlib import Path

from ..agents.docs import DocsAgent
from ..schemas import DiagnosticReport, Evidence, Netlist
from ..storage import write_model
from ..telemetry import span
from .index import IndexNotBuilt, rag_search

SNIPPET_CHARS = 500
# Generic parts are described by many datasheets; other types are matched by their name.
GENERIC_QUERIES = {
    "led": "LED anode cathode forward voltage forward current absolute maximum ratings светодиод прямой ток",
    "resistor": "resistor power rating tolerance резистор мощность рассеяния",
    "electrolytic_capacitor": "electrolytic capacitor rated voltage polarity конденсатор полярность",
    "capacitor": "capacitor rated voltage конденсатор напряжение",
    "diode": "diode forward current reverse voltage диод обратное напряжение",
}
SKIPPED_TYPES = {"dc_source", "wire", "jumper", "ground"}

Search = Callable[..., list[dict]]


def evidence_for_netlist(
    netlist: Netlist, search: Search = rag_search, per_component: int = 1,
) -> list[Evidence]:
    """One query per component type. Unknown parts get no evidence instead of a near miss."""
    evidence: list[Evidence] = []
    seen: set[tuple[str, int]] = set()
    for component_type in dict.fromkeys(component.type for component in netlist.components):
        if component_type in SKIPPED_TYPES:
            continue
        if component_type in GENERIC_QUERIES:
            hits = search(GENERIC_QUERIES[component_type], per_component)
        else:
            query = f"{component_type} absolute maximum ratings pinout распиновка"
            hits = search(query, per_component, require_terms=[component_type])
        for hit in hits:
            key = (hit["file"], hit["page_number"])
            if key in seen:
                continue
            seen.add(key)
            evidence.append(Evidence(
                kind="rag", text=hit["text"][:SNIPPET_CHARS],
                source=hit["file"], page=hit["page_number"],
            ))
    return evidence


async def lookup(netlist: Netlist, search: Search) -> list[Evidence]:
    with span("rag", component_count=len(netlist.components)) as info:
        try:
            evidence = await asyncio.to_thread(evidence_for_netlist, netlist, search)
        except IndexNotBuilt:
            info["outcome"] = "index_missing"
            return []
        info["source_count"] = len(evidence)
        return evidence


async def _turn_evidence(turn: Path, search: Search) -> list[Evidence]:
    return await lookup(Netlist.model_validate_json((turn / "02_netlist.json").read_bytes()), search)


async def rag_docs(turn: Path, *, search: Search = rag_search) -> None:
    evidence = await _turn_evidence(turn, search)
    if evidence:
        summary = "Расчёт цепи недоступен. Ниже приведены ссылки на даташиты."
    else:
        summary = "Расчёт цепи недоступен. Не удалось найти справочные данные по компонентам в локальной базе."
    write_model(turn / "03_specs_and_sim.json", DiagnosticReport(summary=summary, evidence=evidence))


def with_rag_evidence(agent: DocsAgent, search: Search = rag_search) -> DocsAgent:
    """Run a Docs adapter, then append RAG citations for the netlist components."""

    async def wrapped(turn: Path) -> None:
        await agent(turn)
        report = DiagnosticReport.model_validate_json(
            (turn / "03_specs_and_sim.json").read_bytes()
        )
        found = await _turn_evidence(turn, search)
        known = {(item.source, item.page) for item in report.evidence}
        report.evidence.extend(item for item in found if (item.source, item.page) not in known)
        write_model(turn / "03_specs_and_sim.json", report)

    return wrapped
