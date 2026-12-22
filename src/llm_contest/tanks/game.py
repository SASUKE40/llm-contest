"""The tank game as the contest sees it."""

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..bots import BATTLE_LIMIT, LOAD_LIMIT, TICK_LIMIT
from ..game import Card, Game
from ..training import Budget, Gym
from . import arena as a
from .battle import Battle, fight
from .house import house_bots

INTRO = """You are competing in a tank programming contest. Write a Python program that controls a tank.
It will fight programs written by other contestants, in duels and in battles with everyone at once.
You do not play yourself: only your code does, so its algorithm decides the result.
"""

RL_INTRO = """You are competing in a reinforcement learning contest. Write a Python program that LEARNS to control
a tank. It is trained in a simulator, then the trained tank fights those of other contestants, in duels
and in battles with everyone at once. Every contestant gets the same training budget, so the quality of
your learning algorithm decides the result.
"""

RULES = f"""
# Scoring

You score by outlasting other tanks. Dealing damage only matters because it destroys rivals and
restores your energy.

# Battlefield

- It is {a.WIDTH} wide and {a.HEIGHT} high. x grows to the right, y grows DOWNWARDS. All angles are radians as returned
  by math.atan2(dy, dx).
- Every battle has a different map with up to 8 rectangular walls. They block tanks, shells and sight. Gaps
  between walls, and between walls and the border, are at least {a.GAP} wide.
- Tanks are circles of radius {a.RADIUS} and start far apart, facing the centre, with {a.ENERGY:g} energy.
- A safe circle around the centre starts shrinking at tick {a.ZONE_START} and is gone at tick {a.ZONE_END}. Outside it a
  tank loses {a.ZONE_DAMAGE} energy per tick. A battle lasts at most {a.MAX_TICKS} ticks.

# Each tick

All tanks act at the same time, in this order: tanks turn and drive, shells already in flight move
and hit, tanks fire, the zone does its damage, and tanks with no energy left are destroyed.

- Driving: speed moves towards `drive` * {a.MAX_SPEED:g} by at most {a.ACCELERATION} per tick, then the tank moves by its speed along
  its heading. Negative `drive` reverses. A blocked tank slides along the obstacle at half speed.
- Turning: the body turns at most {a.BODY_TURN} per tick. The gun turns at most {a.GUN_TURN} per tick, independently of the
  body.
- Firing: `fire` is the power, {a.MIN_POWER:g} to {a.MAX_POWER:g} (0 means hold fire). It costs that much energy, and you need more than
  that to fire. The shell leaves from the tank's centre along the gun at 18 - 3 * power per tick, so slower than
  you might like at long range, and does 6 * power - 1 damage. A hit gives you back 2 * power energy. You can
  fire again after round(8 + 6 * power) ticks.
- Shells hit any tank except the one that fired them.

# What a bot gets and returns

`Bot.tick(view)` is called every tick and returns a dict, or None to coast.

`info` = {{"id": your tank id, "tanks": number of tanks, "walls": [{{"x", "y", "w", "h"}}, ...]}}, where x, y is
the top left corner of a wall.

`view` = {{
  "tick": int,
  "me": {{"x", "y", "heading", "gun", "speed", "energy", "reload"}},   # gun is an absolute angle; can fire at reload <= 1
  "enemies": [{{"id", "x", "y", "heading", "gun", "speed", "energy"}}, ...],   # only those in line of sight
  "shells": [{{"x", "y", "heading", "speed", "power"}}, ...],   # enemy shells in line of sight
  "alive": number of tanks left, including you,
  "zone": {{"x", "y", "r"}},   # the safe circle now
  "events": [...]   # since your last tick:
      {{"type": "hit_by", "id", "damage"}}, {{"type": "hit", "id", "damage"}}, {{"type": "blocked"}}, {{"type": "death", "id"}}
}}

Return any of these keys; missing ones mean 0:
{{"drive": -1..1, "turn": radians, "turn_gun": radians, "fire": 0 or 1..3}}. Values that are too large are
clamped.

# Limits

- Python 3.11 or later with NumPy, one CPU core, no other packages, no network, files or other processes. The same Bot object is
  used for one whole battle, and nothing carries over to the next.
- Loading, including __init__, may take {LOAD_LIMIT:g} s. One tick may take {TICK_LIMIT:g} s and all ticks together {BATTLE_LIMIT:g} s, so
  aim for under 3 ms per tick.
- An exception, a missed limit, an unknown key or a non-finite number destroys your tank at once.
- print() goes nowhere. You will get a practice report instead.
"""

ENV = f"""- env.reset(opponents=["sniper"], seed=None) starts a battle on a new random map and returns your
  first view. It takes 1 to {a.MAX_TANKS - 1} opponents. Each is "turret" (stands still, shoots straight at you),
  "hunter" (chases and shoots), "sniper" (strafes and leads its aim; the strongest) or any callable that
  takes `info` and returns an object with tick(view), for self-play: lambda info: Bot(info, params).
- env.info is your `info` for the current battle.
- env.step(action) advances one tick with a dict like the one Bot.tick returns. It returns (view, done,
  points). When done, points is the share of rivals you outlasted (a tie counts half); otherwise None.
  There is no other reward: shape your own from the views and events.
"""

ADVICE = """Think about finding a path round walls, aiming at where a moving target will be, dodging shells you
can see, using cover, managing energy, and the shrinking zone."""

RL_ADVICE = """Think about which features make the problem learnable, how often to decide (a battle can last over
1,000 ticks), sparse rewards, how fast your learner is in NumPy, how the budget is best spent, and
not overfitting to one opponent."""


def gym() -> Gym:
    here = Path(__file__).parent
    return Gym(
        modules={
            "llm_contest.env": (here.parent / "env.py").read_text(),
            "llm_contest.tanks.arena": (here / "arena.py").read_text(),
            "llm_contest.tanks.gym": (here / "gym.py").read_text(),
        },
        house={b.name.removeprefix("house-"): b.code for b in house_bots()},
    )


def fight_all(card: Card, jobs: int = 1, on_done=None) -> list[Battle]:
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(fight, *entry) for entry in card]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if on_done:
                on_done(done, len(card))
    return [f.result() for f in futures]


def summary(b: Battle) -> str:
    me, foe = b.fighters
    result = {1.0: "won", 0.0: "lost"}.get(me.points, "drew")
    how = f"your tank was destroyed by: {me.cause}" if me.cause else "your tank survived"
    return (
        f"{result} at tick {b.ticks}; {how}. "
        f"Your shells hit {me.hits}/{me.shots}, theirs {foe.hits}/{foe.shots}."
    )


def trace(b: Battle) -> str:
    walls = "; ".join(f"x={x:.0f} y={y:.0f} w={w:.0f} h={h:.0f}" for x, y, w, h in b.walls)
    lines = [
        f"Trace of {b.seed} against {b.fighters[1].name}. Walls: {walls}",
        "tick | you: x y energy | enemy: x y energy | distance | zone radius",
    ]
    step = max(1, len(b.frames) // 30)
    for tick, zone, (me, foe), _ in b.frames[::step]:
        if me and foe:
            distance = math.hypot(me[0] - foe[0], me[1] - foe[1])
            lines.append(
                f"{tick} | {me[0]} {me[1]} {me[4]} | {foe[0]} {foe[1]} {foe[4]} "
                f"| {distance:.0f} | {zone}"
            )
    return "\n".join(lines)


def accuracy(fighters: list) -> str:
    shots = sum(f.shots for f in fighters)
    return f"{100 * sum(f.hits for f in fighters) / shots:.0f}%" if shots else "–"


def page_data(battles: list[Battle]) -> dict:
    return {
        "width": a.WIDTH,
        "height": a.HEIGHT,
        "radius": a.RADIUS,
        "names": list(dict.fromkeys(f.name for b in battles for f in b.fighters)),
        "battles": [
            {
                "tanks": [f.name for f in b.fighters],
                "points": [f.points for f in b.fighters],
                "causes": [f.cause for f in b.fighters],
                "walls": [[round(v) for v in w] for w in b.walls],
                "frames": b.frames,
            }
            for b in battles
        ],
    }


def replay_page(data: dict) -> str:
    page = (Path(__file__).parent / "replay.html").read_text()
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("/*DATA*/null", text)


TANKS = Game(
    piece="tank",
    unit="ticks",
    max_players=a.MAX_TANKS,
    baseline="house-sniper",
    practice_rounds=4,
    budget=Budget(ticks=1_000_000, seconds=300),
    house_bots=house_bots,
    gym=gym,
    intro=INTRO,
    rl_intro=RL_INTRO,
    rules=RULES,
    env=ENV,
    speed="50,000 ticks per second",
    advice=ADVICE,
    rl_advice=RL_ADVICE,
    fight=fight,
    fight_all=fight_all,
    summary=summary,
    trace=trace,
    stat="Accuracy",
    show_stat=accuracy,
    frame_rate=30,
    page_data=page_data,
    replay_page=replay_page,
)
