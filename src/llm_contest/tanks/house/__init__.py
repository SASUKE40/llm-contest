"""Hand-written bots to practise against."""

from functools import cache
from pathlib import Path

from ..battle import Entrant


@cache
def house_bots() -> tuple[Entrant, ...]:
    return tuple(
        Entrant(f"house-{name}", (Path(__file__).parent / f"{name}.py").read_text())
        for name in ("hunter", "sniper", "turret")
    )
