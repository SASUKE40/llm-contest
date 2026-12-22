"""One Teeworlds match with the contest's rules. Also runs in the learner's sandboxed process."""

import math
import random

from teeunit.lockstep.engine import TILE, Engine

HOLD = 5  # game ticks per turn; the game runs at 50 ticks per second
TURNS = 600  # one minute
MAX_TEES = 8
MAPS = ("dm1", "dm3", "dm8", "dm9", "lms1")  # the small ones
WARM_UP = 10  # turns: half a second until everybody appears, then some tumbling about, so that
# no two matches start alike

_engines = {}


def parse(action) -> dict | None:
    """Check a bot's action and turn it into one for the engine."""
    if action is None:
        return None
    if not isinstance(action, dict):
        raise ValueError("an action must be a dict or None")  # noqa: TRY004 - one kind of error
    if unknown := set(action) - {"move", "aim_x", "aim_y", "jump", "fire", "hook", "weapon"}:
        raise ValueError(f"unknown in an action: {', '.join(sorted(map(str, unknown)))}")
    for key, value in action.items():
        if not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number, not {value!r:.50}")
    # The engine takes whole numbers and only cares about the direction.
    angle = math.atan2(action.get("aim_y", 0), action.get("aim_x", 0))
    move = action.get("move", 0)
    return {
        "move": (move > 0) - (move < 0),
        "aim_x": round(10_000 * math.cos(angle)),
        "aim_y": round(10_000 * math.sin(angle)),
        "jump": bool(action.get("jump")),
        "fire": 2 if action.get("fire") else 0,  # a fresh press every turn
        "hook": bool(action.get("hook")),
        "weapon": int(action.get("weapon", 0)),
    }


class Match:
    """`files` says where the engine's library and maps are.

    With `ctf` it is capture the flag, on a map with flags, and a player does not see its teammates.
    Bots written for the deathmatch would only shoot at them.
    """

    def __init__(self, players: int, seed: str, files: dict, map=None, turns=TURNS, ctf=False):
        if not 2 <= players <= MAX_TEES:
            raise ValueError(f"a match has 2 to {MAX_TEES} tees")
        rng = random.Random(seed)
        self.map = rng.choice(MAPS) if map is None else map
        if self.map not in files["maps"]:
            known = ", ".join(files["maps"])
            raise ValueError(f"unknown map {self.map!r}, choose from: {known}")
        number = rng.getrandbits(64)
        key = files["library"], self.map, ctf
        if key in _engines:
            self.engine = _engines[key]
            self.engine.reset(number, players)
        else:
            options = {"ctf": True} if ctf else {}
            self.engine = _engines[key] = Engine(
                self.map, players, number, files["library"], files["maps"][self.map], **options
            )
        self.sides = self.engine.teams().players if ctf else None
        self.players, self.turns, self.turn = players, turns, 0
        for _ in range(WARM_UP):
            tumble = [
                {"move": rng.randint(-1, 1), "jump": rng.random() < 0.3} for _ in range(players)
            ]
            self.engine.step(tumble, HOLD)

    @property
    def over(self) -> bool:
        return self.turn >= self.turns

    def info(self, player: int) -> dict:
        return {
            "id": player,
            "players": self.players,
            "turns": self.turns,
            "map_name": self.map,
            "map": self.engine.map,
            "tile": TILE,
            # The ninja first appears after 90 seconds, so never.
            "pickups": [p for p in self.engine.pickups if p["kind"] != "ninja"],
        }

    def view(self, player: int) -> dict:
        view = self.engine.view(player)
        del view["tick"]
        if self.sides:
            mine = self.sides[player]
            view["others"] = [t for t in view["others"] if self.sides[t["id"]] != mine]
        view["turn"] = self.turn
        view["scores"] = [s._asdict() for s in self.engine.scores()]
        return view

    def step(self, actions: dict[int, dict | None]) -> None:
        """Play one turn with parsed actions; players without one let go of everything."""
        # Teeworlds brings the dead back after 3 seconds, or after half a second if they hold fire.
        # Nobody should have to know that, so it is done for them.
        alive = {t["id"] for t in self.engine.view(-1)["others"]}
        self.engine.step(
            [actions.get(i) if i in alive else {"fire": 1} for i in range(self.players)], HOLD
        )
        self.turn += 1

    def points(self, broken=()) -> list[float]:
        """The share of rivals each player beat; a tie counts half. Broken bots come last.

        In capture the flag the winning team gets 1 and the other 0, or both a half.
        """
        if self.sides:
            mine = self.engine.teams().scores
            return [(mine[s] > mine[1 - s]) + (mine[s] == mine[1 - s]) / 2 for s in self.sides]
        keys = [
            (i not in broken, 0 if i in broken else s.score)
            for i, s in enumerate(self.engine.scores())
        ]
        return [
            sum((k > o) + (k == o) / 2 for j, o in enumerate(keys) if j != i) / (len(keys) - 1)
            for i, k in enumerate(keys)
        ]
