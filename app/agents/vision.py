from collections.abc import Awaitable, Callable
from pathlib import Path

# Read input.json and optional previous_netlist.json from the turn directory.
# Write a validated 02_netlist.json to that directory.
VisionAgent = Callable[[Path], Awaitable[None]]
