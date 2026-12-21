"""Hand-written bots to practise against. Each is one self-contained program."""

from functools import cache
from pathlib import Path

from ...bots import Entrant


@cache
def house_bots() -> tuple[Entrant, ...]:
    return tuple(
        Entrant(f"house-{name}", _program(name)) for name in ("dummy", "hunter", "fighter")
    )


def _program(name: str) -> str:
    """The bot with what it uses from moves.py in front of it instead of imported."""
    here = Path(__file__).parent
    bot = (here / f"{name}.py").read_text()
    return (here / "moves.py").read_text() + "\n\n" + bot[bot.index("class Bot") :]
