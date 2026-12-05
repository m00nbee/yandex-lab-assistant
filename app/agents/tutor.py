from pathlib import Path

from ..schemas import DiagnosticReport, Netlist
from ..storage import write_text

POWER_WARNING = "Отключите питание перед проверкой и подтвердите это в интерфейсе."
RISK_NAMES = {
    "short_circuit": "короткое замыкание",
    "overheating": "перегрев",
    "unsafe_voltage": "опасное напряжение",
}


def run(turn: Path, question: str | None = None) -> str:
    if question is None:
        # Ensure the diagnostic reply belongs to a validated circuit artifact.
        Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())
        report = DiagnosticReport.model_validate_json(
            (turn / "03_specs_and_sim.json").read_bytes()
        )
        reply = report.summary
        if report.risks:
            risks = ", ".join(RISK_NAMES[risk] for risk in report.risks)
            # The warning goes first (FR-5), but the diagnosis itself must stay visible.
            reply = (
                f"{POWER_WARNING}\n\nРезультат проверки указывает на риск: {risks}."
                f"\n\n{report.summary}"
            )
        citations = [
            f"{item.source}, стр. {item.page}" if item.page else item.source
            for item in report.evidence
        ]
        if citations:
            reply += "\n\nИсточники\n\n" + "\n".join(f"- {item}" for item in citations)
    else:
        reply = question
    write_text(turn / "04_final_reply.md", reply + "\n")
    return reply
