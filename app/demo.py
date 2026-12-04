import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from .orchestrator import Orchestrator
from .schemas import Ambiguity, Component, DiagnosticReport, Event, Net, Netlist
from .storage import write_model

QUESTION = "Катод D1 подключён к минусовой шине? Ответьте «да» или «нет»."


async def fixture_vision(turn: Path) -> None:
    event = Event.model_validate_json((turn / "input.json").read_bytes())
    answer = event.text.strip().casefold().rstrip(".")
    resolved = event.kind == "clarify" and answer in {"да", "нет"}
    return_pins = ["V1.-"]
    nets = [
        Net(id="VCC", pins=["V1.+", "R1.1"]),
        Net(id="N1", pins=["R1.2", "D1.A"]),
        Net(id="GND", pins=return_pins),
    ]
    if resolved and answer == "да":
        nets[-1].pins.append("D1.K")
    if resolved and answer == "нет":
        nets.append(Net(id="NC_D1", pins=["D1.K"]))
    write_model(turn / "02_netlist.json", Netlist(
        board_type="breadboard",
        components=[
            Component(id="V1", type="dc_source", pins=["+", "-"], params={"voltage_v": 5}),
            Component(id="R1", type="resistor", pins=["1", "2"], params={"resistance_ohm": 10}),
            Component(id="D1", type="led", pins=["A", "K"]),
        ],
        nets=nets,
        ambiguities=[] if resolved else [
            Ambiguity(id="Q1", kind="connection", target="D1.K", question=QUESTION)
        ],
    ))


async def fixture_docs(turn: Path) -> None:
    netlist = Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())
    if any(net.id == "NC_D1" for net in netlist.nets):
        report = DiagnosticReport(summary="В тестовой схеме катод D1 не подключён.")
    else:
        report = DiagnosticReport(
            summary="В тестовом отчёте отмечен риск перегрева.",
            risks=["overheating"],
        )
    write_model(turn / "03_specs_and_sim.json", report)


async def run(root: Path) -> None:
    app = Orchestrator(root, fixture_vision, fixture_docs)
    session = app.new_session()
    session = await app.handle(session.id, Event(
        kind="message", text="Светодиод не горит.", kit_item="Красный светодиод"
    ))
    print(session.reply)

    app = Orchestrator(root, fixture_vision, fixture_docs)
    session = await app.handle(session.id, Event(kind="clarify", text="да", target="Q1"))
    print(session.reply)
    for action in session.pending:
        session = await app.handle(
            session.id, Event(kind="approve", target=str(action.id))
        )
    print(session.reply)
    print(f"Профиль: {app.files.profile().available_kit}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сквозной прогон с тестовыми данными")
    parser.add_argument("--root", type=Path, help="Сохранить артефакты в этой папке")
    args = parser.parse_args()
    if args.root is not None:
        asyncio.run(run(args.root))
    else:
        with TemporaryDirectory() as root:
            asyncio.run(run(Path(root)))


if __name__ == "__main__":
    main()
