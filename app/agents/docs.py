from collections.abc import Awaitable, Callable
from pathlib import Path

# Read 02_netlist.json and write 03_specs_and_sim.json in the turn directory.
# An adapter that sends evidence to a model must inspect it first.
DocsAgent = Callable[[Path], Awaitable[None]]
