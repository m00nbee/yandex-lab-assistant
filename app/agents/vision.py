"""Vision & Topology Agent: reads input.json (+ optional image / previous_netlist.json) and writes 02_netlist.json."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

# Read input.json and optional previous_netlist.json from the turn directory.
# Write a validated 02_netlist.json to that directory.
VisionAgent = Callable[[Path], Awaitable[None]]


async def vision_agent(turn: Path) -> None:
    """Real CV & Topology agent combining YOLO, OpenCV, OCR, and single-call VLM synthesis."""
    from ..cv.pipeline import analyze_turn

    await analyze_turn(turn)


def eval_factory(_case: object) -> VisionAgent:
    """Adapter factory for `python -m evaluation.run --vision app.agents.vision:eval_factory`."""
    return vision_agent
