"""Teeworlds as the contest sees it."""

import json
from pathlib import Path

from ..bots import BATTLE_LIMIT, LOAD_LIMIT, TICK_LIMIT
from ..game import Game
from ..training import Budget, Gym
from .battle import Battle, engine_files, fight, fight_all
from .house import house_bots

TURNS, HOLD, MAX_TEES = 600, 5, 8  # as in match.py, which needs teeunit; a test compares them
MAPS = ("dm1", "dm3", "dm8", "dm9", "lms1")

INTRO = """You are competing in a Teeworlds programming contest. Write a Python program that plays the 2D shooter
Teeworlds. It will fight programs written by other contestants, in duels and in matches with everyone
at once. You do not play yourself: only your code does, so its algorithm decides the result.
"""

RL_INTRO = """You are competing in a reinforcement learning contest. Write a Python program that LEARNS to play the 2D
shooter Teeworlds. It is trained in the real game, then your trained player fights those of other
contestants, in duels and in matches with everyone at once. Every contestant gets the same training
budget, so the quality of your learning algorithm decides the result.
"""

RULES = f"""
# Scoring

It is a deathmatch without teams. A kill is worth 1 point. Dying by your own fault (your own grenade, or a
deadly tile) costs 1 point; being killed costs nothing, but you lose your weapons. After {TURNS} turns, one
minute, you beat every player with a lower score than yours. A tie counts half.

# The game

This is the unmodified game logic of Teeworlds 0.7.5, deathmatch, on its maps {", ".join(MAPS)}. It runs at 50
ticks per second. Your program is asked once per turn, and a turn is {HOLD} ticks.

- x grows to the right, y grows DOWNWARDS. A map tile is 32 units, a player ("tee") is a circle of radius
  14. Velocities are in units per tick.
- Running: up to 10 per tick on the ground, 5 in the air. Gravity adds 0.5 per tick. A jump starts at 13.2
  upwards and rises about 5.5 tiles; one more jump in the air starts at 12. Each jump needs a new press, so
  let go of `jump` for a turn in between.
- Hook: while `hook` is held it flies where you aimed when you pressed it, up to 380 units. It grips solid tiles
  and players and pulls you towards a tile, or a player towards you. On unhookable tiles it finds no
  grip. Let go to release it, and press again to throw it anew. Hooks are the fastest way up and around.
- You start with 10 health, 0 armor, the hammer and the gun. Both health and armor go up to 10. With armor, damage
  above 1 takes 1 from health and the rest from armor, and damage of 1 takes armor only.
- The dead come back after half a second, somewhere away from the others.

| weapon | damage | reload | shot |
|---|---|---|---|
| 1 hammer | 3 | 0.12 s, 0.33 s after a hit | reaches about 30 units beyond your own body |
| 2 gun | 1 | 0.12 s | 44 per tick, nearly straight; 10 shots, one more every 0.5 s |
| 3 shotgun | 1 for each of 5 pellets | 0.5 s | 55 per tick, spreads, reaches about 500 units; 10 shots |
| 4 grenade | up to 6 within 135 units | 0.5 s | 20 per tick, falls 0.0007 * distance^2, 2 s; 10 shots |
| 5 laser | 5 | 0.8 s | hits at once, 800 units, bounces once; 10 shots |

- Your own grenade hurts you half as much, and its blast throws you: jumping off one is a way to move.
- Touch a pickup to take it. Health and armor add 1. A weapon comes with full ammunition. A pickup
  returns after 15 s.

# What a bot gets and returns

`Bot.tick(view)` is called every turn and returns a dict, or None to let go of everything.

`info` = {{"id": your player id, "players": number of players, "turns": length of the match, "tile": 32,
"map_name": str, "map": [row, ...], "pickups": [{{"kind", "x", "y"}}, ...]}}. `map[y // 32][x // 32]` is " " for air, "#"
for solid, "=" for solid and unhookable, "x" for deadly. `pickups` lists where all of them appear; kinds are
"health", "armor", "shotgun", "grenade", "laser".

`view` = {{
  "turn": int,
  "me": a tee, or None while you are dead,
  "others": [tee, ...],   # those within about 1000 units left and right, 800 up and down, also behind walls
  "shots": [{{"weapon", "x", "y", "vx", "vy"}}, ...],   # everybody's bullets and grenades in that area, yours too
  "lasers": [{{"x", "y", "to_x", "to_y", "age"}}, ...],
  "pickups": [{{"kind", "x", "y"}}, ...],   # those in that area that can be taken now
  "hits": how many times you hurt someone during the last turn,
  "scores": [{{"score", "kills", "deaths"}}, ...]   # by player id
}}

A tee = {{"id", "x", "y", "vx", "vy", "aim": radians as from math.atan2(dy, dx), "move": -1, 0 or 1, "weapon": 1 to 5,
"hook": "", "flying" or "attached", "hook_x", "hook_y", "hooked": id of the player on its hook or -1,
"grounded": bool, "air_jump": bool, whether the jump in the air is left, "since_shot": ticks}}. `me` also has "health",
"armor", "ammo" (-1 = no limit) and "weapons", the list of those you own. The others have "clear" instead: whether
no wall is on the straight line between you.

Return any of these keys; missing ones mean 0:
{{"move": -1, 0 or 1, "aim_x", "aim_y": direction from you to where you aim, "jump": 0 or 1, "fire": 0 or 1, "hook": 0 or
1, "weapon": 1 to 5 to switch to one you own, or 0}}. Buttons are held down for the whole turn. `fire` counts as a new
press every turn, so keep it at 1 to go on shooting. Nothing else carries over: return all you want, every
turn.

# Limits

- Python 3.11 or later with NumPy, one CPU core, no other packages, no network, files or other processes. The
  same Bot object is used for one whole match, and nothing carries over to the next.
- Loading, including __init__, may take {LOAD_LIMIT:g} s. One turn may take {TICK_LIMIT:g} s and all turns together {BATTLE_LIMIT:g} s, so
  aim for under 8 ms per turn.
- An exception, a missed limit, an unknown key or a non-finite number takes you out of the match, which you
  then lose to everyone who is still in it.
- print() goes nowhere. You will get a practice report instead.
"""

ENV = f"""- env.reset(opponents=["fighter"], seed=None, map=None, turns={TURNS}) starts a match and returns your first view.
  It takes 1 to {MAX_TEES - 1} opponents. Each is "dummy" (stands still and shoots at you), "hunter" (runs at you with gun and
  hammer), "fighter" (collects weapons and health and leads its aim; the strongest) or any callable
  that takes `info` and returns an object with tick(view), for self-play: lambda info: Bot(info, params).
  `map` picks one of {", ".join(MAPS)} instead of a random one, and fewer `turns` make a shorter match.
- env.info is your `info` for the current match.
- env.step(action) plays one turn with a dict like the one Bot.tick returns. It returns (view, done, points).
  When done, points is the share of rivals you beat (a tie counts half); otherwise None. There is no
  other reward: shape your own from the views, for example from hits, health and scores.
"""

ADVICE = """Think about finding a way through the map with jumps and the hook, which pickups are worth a detour, aiming
at where a moving target will be, which weapon suits which distance, and dodging what flies at you."""

RL_ADVICE = """Think about which features make the problem learnable, whether to decide every turn, sparse rewards, how fast
your learner is in NumPy, how the budget is best spent, and not overfitting to one opponent or map."""


def gym() -> Gym:
    files = engine_files()
    from teeunit.lockstep import engine

    here = Path(__file__).parent
    return Gym(
        modules={
            "teeunit.lockstep.engine": Path(engine.__file__).read_text(),
            "llm_contest.env": (here.parent / "env.py").read_text(),
            "llm_contest.tees.match": (here / "match.py").read_text(),
            "llm_contest.tees.gym": (here / "gym.py").read_text(),
        },
        house={b.name.removeprefix("house-"): b.code for b in house_bots()},
        options={"files": files},
        files=(files["library"], *files["maps"].values()),
    )


def summary(b: Battle) -> str:
    me, foe = b.fighters
    result = {1.0: "won", 0.0: "lost"}.get(me.points, "drew")
    return (
        f"{result} {me.score}:{foe.score} on {b.map}. You killed it {me.kills} times and died "
        f"{me.deaths} times; it died {foe.deaths} times."
    )


def trace(b: Battle) -> str:
    lines = [
        f"Trace of {b.seed} against {b.fighters[1].name} on {b.map}.",
        "turn | you: x y health armor weapon | enemy: the same | score",
    ]
    step = max(1, len(b.frames) // 40)
    for turn in range(0, len(b.frames), step):
        tees, *_, scores = b.frames[turn]
        cells = [f"{t[0]} {t[1]} {t[4]} {t[5]} {t[3]}" if t else "dead" for t in tees]
        lines.append(f"{turn} | {cells[0]} | {cells[1]} | {scores[0]}:{scores[1]}")
    return "\n".join(lines)


def kills_and_deaths(fighters: list) -> str:
    return f"{sum(f.kills for f in fighters)} / {sum(f.deaths for f in fighters)}"


def page_data(battles: list[Battle]) -> dict:
    return {
        "names": list(dict.fromkeys(f.name for b in battles for f in b.fighters)),
        "maps": {b.map: b.walls for b in battles},
        "battles": [
            {
                "map": b.map,
                "tees": [f.name for f in b.fighters],
                "points": [f.points for f in b.fighters],
                "errors": [bool(f.error) for f in b.fighters],
                "frames": b.frames,
            }
            for b in battles
        ],
    }


def replay_page(data: dict) -> str:
    page = (Path(__file__).parent / "replay.html").read_text()
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("/*DATA*/null", text)


TEES = Game(
    piece="tee",
    unit="turns",
    max_players=MAX_TEES,
    baseline="house-fighter",
    practice_rounds=10,
    budget=Budget(ticks=1_000_000, seconds=300),
    house_bots=house_bots,
    gym=gym,
    intro=INTRO,
    rl_intro=RL_INTRO,
    rules=RULES,
    env=ENV,
    speed="10,000 to 40,000 turns per second, depending on the opponents",
    advice=ADVICE,
    rl_advice=RL_ADVICE,
    fight=fight,
    fight_all=fight_all,
    summary=summary,
    trace=trace,
    stat="Kills / deaths",
    show_stat=kills_and_deaths,
    frame_rate=10,
    page_data=page_data,
    replay_page=replay_page,
)
