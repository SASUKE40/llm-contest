"""A small example learner for Teeworlds: evolution strategies on a linear policy.

uv run llm-contest tees --rl --allow-code --no-models --bot examples/es_tee.py
"""

import math
import random
from collections import deque

import numpy as np

# The game looks the same in a mirror. So running and aiming sideways depend only on what is to the left
# or right, and everything else only on the rest. That halves the number of weights to learn.
SIDEWAYS, OTHER = 5, 13
WAYS = {}  # walking distances to a tile, by map and tile


def init_params():
    return np.zeros(2 * SIDEWAYS + 4 * OTHER)


def distances(name, rows, goal):
    """Steps to the goal from every tile."""
    key = (name, goal)
    if key not in WAYS:
        steps, queue = {goal: 0}, deque([goal])
        while queue:
            x, y = here = queue.popleft()
            for near in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if near not in steps and rows[near[1]][near[0]] == " ":
                    steps[near] = steps[here] + 1
                    queue.append(near)
        WAYS[key] = steps
    return WAYS[key]


class Bot:
    def __init__(self, info, params):
        self.sideways = params[: 2 * SIDEWAYS].reshape(2, SIDEWAYS)
        self.other = params[2 * SIDEWAYS :].reshape(4, OTHER)
        self.info, self.rows = info, info["map"]
        self.goal, self.jumped, self.far = None, False, 0

    def ray(self, me, angle, reach):
        """The tiles from the tee in one direction, up to and including the first wall."""
        x, y, dx, dy = me["x"], me["y"], 16 * math.cos(angle), 16 * math.sin(angle)
        for _ in range(int(reach // 16)):
            x, y = x + dx, y + dy
            tile = int(x // 32), int(y // 32)
            yield tile
            if self.rows[tile[1]][tile[0]] != " ":
                return

    def way(self, me, steps, here):
        """The furthest point of the shortest way that is in a straight line from the tee."""
        point = here
        for _ in range(9):
            x, y = here
            near = ((x, y - 1), (x + 1, y), (x - 1, y), (x, y + 1))
            here = min(near, key=lambda t: steps.get(t, 1 << 20))
            if steps.get(here, 1 << 20) >= steps.get(point, 0):
                break
            dx, dy = here[0] * 32 + 16 - me["x"], here[1] * 32 + 16 - me["y"]
            tiles = self.ray(me, math.atan2(dy, dx), math.hypot(dx, dy))
            if any(self.rows[b][a] != " " for a, b in tiles):
                break
            point = here
        return point[0] * 32 + 16 - me["x"], point[1] * 32 + 16 - me["y"]

    def hold(self, me, steps):
        """The direction in which the hook would grip furthest along the way, and how far."""
        best, gain = (0.0, 0.0), 2
        for k in range(1, 12):
            angle, before = -math.pi * k / 12, None
            for tile in self.ray(me, angle, 370):
                if self.rows[tile[1]][tile[0]] == "#":
                    ahead = self.far - steps.get(before, 1 << 20)
                    if ahead > gain:
                        best, gain = (math.cos(angle), math.sin(angle)), ahead
                before = tile
        return *best, gain - 2

    def features(self, view):
        me = view["me"]
        foe = min(
            view["others"],
            key=lambda o: math.hypot(o["x"] - me["x"], o["y"] - me["y"]),
            default=None,
        )
        clear = near = foe_x = foe_y = 0.0
        if foe:
            self.goal = foe
            dx, dy = foe["x"] - me["x"], foe["y"] - me["y"]
            distance = math.hypot(dx, dy) + 1
            if foe["clear"]:
                clear, near = 1.0, math.exp(-distance / 200)
                foe_x, foe_y = dx / distance, dy / distance
        here = int(me["x"] // 32), int(me["y"] // 32)
        if self.goal is None or (self.far < 2 and not foe):
            self.goal = random.choice(self.info["pickups"])  # nobody in sight: look around
        goal = int(self.goal["x"] // 32), int(self.goal["y"] // 32)
        steps = distances(self.info["map_name"], self.rows, goal)
        self.far = steps.get(here, 0)
        way_x, way_y = (max(-1.0, min(1.0, d / 64)) for d in self.way(me, steps, here))
        hook_x = hook_y = ahead = pull = 0.0
        if me["hook"] == "attached":
            pull = min(1.0, math.hypot(me["hook_x"] - me["x"], me["hook_y"] - me["y"]) / 100)
        else:
            hook_x, hook_y, ahead = self.hold(me, steps)
        ahead = min(ahead, 10) / 10
        ground, air = float(me["grounded"]), float(me["air_jump"])
        speed_x, speed_y, health = me["vx"] / 10, me["vy"] / 10, (me["health"] + me["armor"]) / 10
        return (
            np.array([speed_x, foe_x, way_x, hook_x, foe_x * near]),
            np.array(
                [1.0, speed_y, ground, air, self.jumped, clear, near, foe_y, way_y, hook_y]
                + [ahead, pull, health]
            ),
        )

    def tick(self, view):
        if not view["me"]:
            self.goal = None
            return None
        sideways, other = self.features(view)
        move, aim_x = self.sideways @ sideways
        jump, hook, fire, aim_y = self.other @ other
        self.jumped = bool(jump > 0.1 and not self.jumped)
        return {
            "move": 0 if abs(move) < 0.1 else move,
            "jump": self.jumped,
            "hook": hook > 0.1,
            "fire": fire > 0.1,
            "aim_x": aim_x,
            "aim_y": aim_y,
        }


def episode(env, params, rival, seed, turns):
    """Play a short match. Returns the reward and the match points."""
    view = env.reset([rival], seed=seed, turns=turns)
    bot = Bot(env.info, params)
    reward, far, done = 0.0, None, False
    while not done:
        view, done, points = env.step(bot.tick(view))
        reward += HIT * view["hits"]
        if not view["me"]:
            far = None
            continue
        if far is not None and abs(far - bot.far) < 8:
            reward += CLOSER * (far - bot.far)
        far = bot.far
    mine, other = view["scores"]
    return reward + mine["score"] - 0.5 * other["score"], points


HIT, CLOSER = 0.2, 0.05  # rewards for hurting someone and for a step towards the target
PAIRS, SIGMA, RATE = 16, 0.3, 0.3
TURNS = 150  # shorter matches than in the contest, so that there are more of them
RIVALS = ("hunter", "dummy", "fighter")  # the hunter comes to you, so shooting is learned first
STAGE = 40  # generations until the next rival joins


def train(env, params):
    rng = np.random.default_rng(0)
    generation, wins = 0, []
    while True:
        rivals = RIVALS[: 1 + generation // STAGE]
        rival, seed = rivals[generation % len(rivals)], int(rng.integers(1 << 30))
        noise = rng.standard_normal((PAIRS, params.size))
        gain = np.zeros(PAIRS)
        for i, n in enumerate(noise):
            up, a = episode(env, params + SIGMA * n, rival, seed + i % 4, TURNS)
            down, b = episode(env, params - SIGMA * n, rival, seed + i % 4, TURNS)
            gain[i] = up - down
            wins += [a, b]
        params = params + RATE * np.tensordot(gain, noise, 1) / (PAIRS * (gain.std() + 1e-6))
        generation += 1
        env.save(params)
        if generation % 10 == 0:
            env.log(
                f"generation {generation}, {env.ticks_left} turns left, "
                f"points {np.mean(wins[-20 * PAIRS :]):.2f}, last rival {rival}"
            )
