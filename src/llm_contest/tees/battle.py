"""Fight Teeworlds matches between bots."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import cache

from ..bots import Bots, Entrant
from ..config import ConfigError
from ..game import Card


@dataclass
class Fighter:
    """How one entrant did in one match."""

    name: str
    points: float = 0.0  # share of the other tees with a lower score; a tie counts half
    score: int = 0  # kills minus the times it killed itself
    kills: int = 0
    deaths: int = 0
    error: str = ""


@dataclass
class Battle:
    seed: str
    map: str
    turns: int
    fighters: list[Fighter]
    walls: list[str] = field(default_factory=list)  # the map's rows
    frames: list = field(default_factory=list)


@cache
def engine_files() -> dict:
    """The compiled engine and its maps. The first call downloads and builds them."""
    try:
        from teeunit.lockstep import build
    except ImportError:
        raise ConfigError(
            "this needs teeunit with its lockstep engine; install it with: "
            "uv pip install -e PATH/TO/teeunit"
        ) from None
    from .match import MAPS

    try:
        return {"library": str(build.library()), "maps": {m: str(build.maps()[m]) for m in MAPS}}
    except (OSError, RuntimeError) as e:
        raise ConfigError(f"cannot build the Teeworlds engine: {e}") from None


def fight(entrants: list[Entrant], seed: str, record: bool = False, files=None) -> Battle:
    """Play one match. Only one can run in a process at a time; see fight_all."""
    from .match import Match, parse

    match = Match(len(entrants), seed, files or engine_files())
    frames = []
    with Bots(entrants, [match.info(i) for i in range(match.players)], seed) as bots:
        while True:
            if record:
                frames.append(_frame(match))
            # With at most one working bot left, the result is known.
            if match.over or bots.errors.count("") < 2:
                break
            views = {i: match.view(i) for i, error in enumerate(bots.errors) if not error}
            match.step(bots.ask(views, parse))
        errors = bots.errors
    points = match.points({i for i, e in enumerate(errors) if e})
    fighters = [
        Fighter(e.name, p, *s, error)
        for e, p, s, error in zip(entrants, points, match.engine.scores(), errors, strict=True)
    ]
    walls = match.engine.map if record else []
    return Battle(seed, match.map, match.turn, fighters, walls, frames)


def fight_all(card: Card, jobs: int = 1, on_done=None) -> list[Battle]:
    """The game keeps its state in globals, so parallel matches need their own processes."""
    files = engine_files()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(jobs, len(card)), mp_context=context) as pool:
        futures = [pool.submit(fight, *entry, files) for entry in card]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if on_done:
                    on_done(done, len(card))
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return [f.result() for f in futures]


def _frame(match) -> list:
    """Everything the replay page draws."""
    view = match.engine.view(-1)
    tees = [0] * match.players
    for t in view["others"]:
        hook = [round(t["hook_x"]), round(t["hook_y"])] if t["hook"] else 0
        tees[t["id"]] = [
            round(t["x"]),
            round(t["y"]),
            round(t["aim"], 2),
            t["weapon"],
            t["health"],
            t["armor"],
            hook,
            int(t["since_shot"] < 5),
        ]
    shots = [[s["weapon"], round(s["x"]), round(s["y"])] for s in view["shots"]]
    beams = [[round(b[k]) for k in ("x", "y", "to_x", "to_y")] for b in view["lasers"]]
    pickups = [[p["kind"], round(p["x"]), round(p["y"])] for p in view["pickups"]]
    return [tees, shots, beams, pickups, [s.score for s in match.engine.scores()]]
