"""Fight one tank battle."""

from dataclasses import dataclass, field

from ..bots import Bots, Entrant
from .arena import MAX_TICKS, Arena, Command, zone_radius


@dataclass
class Fighter:
    """How one entrant did in one battle."""

    name: str
    points: float = 0.0  # share of the other tanks it outlasted; a tie counts half
    survived: int = 0  # ticks
    cause: str = ""
    energy: float = 0.0
    shots: int = 0
    hits: int = 0
    dealt: float = 0.0
    error: str = ""


@dataclass
class Battle:
    seed: str
    ticks: int
    fighters: list[Fighter]
    finished: bool = True  # False if on_frame ended it
    walls: list[tuple[float, ...]] = field(default_factory=list)
    frames: list = field(default_factory=list)


def fight(entrants: list[Entrant], seed: str, record: bool = False, on_frame=None) -> Battle:
    """`on_frame(battle, frame)` is called for every recorded picture, and may return False to stop."""
    arena = Arena(len(entrants), seed)
    battle = Battle(seed, 0, [Fighter(e.name) for e in entrants])
    battle.walls = [(w.x, w.y, w.w, w.h) for w in arena.walls]
    with Bots(entrants, [arena.info(t) for t in arena.tanks], seed) as bots:
        while True:
            for tank, error in zip(arena.tanks, bots.errors, strict=True):
                if error and tank.alive:
                    arena.kill(tank, "error")
            if (record or on_frame) and (arena.tick % 2 == 0 or arena.over):
                frame = _frame(arena)
                if record:
                    battle.frames.append(frame)
                if on_frame and not on_frame(battle, frame) and not arena.over:
                    battle.finished = False
                    break
            if arena.over:
                break
            views = {i: arena.view(t) for i, t in enumerate(arena.tanks) if t.alive}
            arena.step(bots.ask(views, Command.parse))

    battle.ticks = arena.tick
    # Outlasting means dying later or, at the time limit, having more energy left.
    lasted = [
        (t.died if t.died is not None else MAX_TICKS + 1, t.energy if t.alive else 0.0)
        for t in arena.tanks
    ]
    for i, (f, t) in enumerate(zip(battle.fighters, arena.tanks, strict=True)):
        rivals = [x for j, x in enumerate(lasted) if j != i]
        f.points = sum((lasted[i] > x) + (lasted[i] == x) / 2 for x in rivals) / len(rivals)
        f.survived, f.cause = t.died if t.died is not None else arena.tick, t.cause
        f.energy, f.shots, f.hits, f.dealt = max(0.0, t.energy), t.shots, t.hits, t.dealt
        f.error = bots.errors[i]
    return battle


def _frame(arena: Arena) -> list:
    tanks = [
        [round(t.x), round(t.y), round(t.heading, 2), round(t.gun, 2), round(t.energy)]
        if t.alive
        else 0
        for t in arena.tanks
    ]
    shells = [[round(s.x), round(s.y), round(s.power, 1)] for s in arena.shells]
    return [arena.tick, round(zone_radius(arena.tick)), tanks, shells]
