"""Mirrored linear policy trained with antithetic evolution strategies."""

import math
from collections import deque

import numpy as np

SIDE, OTHER = 9, 22
N_WEAPONS = 5
WAYS = {}


def init_params():
    return np.zeros(2 * SIDE + (4 + N_WEAPONS) * OTHER + N_WEAPONS)


def distances(name, rows, goal):
    key = (name, goal)
    if key not in WAYS:
        steps, queue = {goal: 0}, deque([goal])
        while queue:
            x, y = here = queue.popleft()
            for near in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= near[1] < len(rows) and 0 <= near[0] < len(rows[near[1]]):
                    if near not in steps and rows[near[1]][near[0]] == " ":
                        steps[near] = steps[here] + 1
                        queue.append(near)
        WAYS[key] = steps
    return WAYS[key]


class Bot:
    def __init__(self, info, params):
        cut = 2 * SIDE
        self.sideways = params[:cut].reshape(2, SIDE)
        self.other = params[cut : cut + (4 + N_WEAPONS) * OTHER].reshape(4 + N_WEAPONS, OTHER)
        self.stick = params[cut + (4 + N_WEAPONS) * OTHER :]
        self.info, self.rows = info, info["map"]
        self.goal, self.jumped, self.far = None, False, 0
        self.goal_index = 0

    def ray(self, me, angle, reach):
        x, y = me["x"], me["y"]
        dx, dy = 16 * math.cos(angle), 16 * math.sin(angle)
        for _ in range(int(reach // 16)):
            x, y = x + dx, y + dy
            tile = int(x // 32), int(y // 32)
            if not (0 <= tile[1] < len(self.rows) and 0 <= tile[0] < len(self.rows[tile[1]])):
                return
            yield tile
            if self.rows[tile[1]][tile[0]] != " ":
                return

    def way(self, me, steps, here):
        point = here
        for _ in range(9):
            x, y = here
            near = ((x, y - 1), (x + 1, y), (x - 1, y), (x, y + 1))
            here = min(near, key=lambda t: steps.get(t, 1 << 20))
            if steps.get(here, 1 << 20) >= steps.get(point, 0):
                break
            dx, dy = here[0] * 32 + 16 - me["x"], here[1] * 32 + 16 - me["y"]
            if any(self.rows[b][a] != " " for a, b in self.ray(me, math.atan2(dy, dx), math.hypot(dx, dy))):
                break
            point = here
        return point[0] * 32 + 16 - me["x"], point[1] * 32 + 16 - me["y"]

    def hold(self, me, steps):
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
        clear = near = foe_x = foe_y = foe_vx = foe_vy = 0.0
        if foe is not None:
            self.goal = foe
            dx, dy = foe["x"] - me["x"], foe["y"] - me["y"]
            distance = math.hypot(dx, dy) + 1
            if foe["clear"]:
                clear, near = 1.0, math.exp(-distance / 250)
                foe_x, foe_y = dx / distance, dy / distance
                foe_vx = (dx + foe["vx"] * distance / 44) / distance
                foe_vy = (dy + foe["vy"] * distance / 44) / distance

        shot_x = shot_y = 0.0
        shot_distance = 300.0
        for shot in view["shots"]:
            dx, dy = shot["x"] - me["x"], shot["y"] - me["y"]
            distance = math.hypot(dx, dy)
            if distance < shot_distance:
                shot_distance = distance
                shot_x, shot_y = dx / (distance + 1), dy / (distance + 1)
        danger = math.exp(-shot_distance / 100) if view["shots"] else 0.0

        here = int(me["x"] // 32), int(me["y"] // 32)
        if self.goal is None or (self.far < 2 and foe is None):
            pickups = self.info["pickups"]
            if pickups:
                self.goal = pickups[self.goal_index % len(pickups)]
                self.goal_index += 1
        if self.goal is None:
            self.goal = {"x": me["x"], "y": me["y"]}
        goal = int(self.goal["x"] // 32), int(self.goal["y"] // 32)
        if not (0 <= goal[1] < len(self.rows) and 0 <= goal[0] < len(self.rows[goal[1]])):
            goal = here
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
        speed_x, speed_y = me["vx"] / 10, me["vy"] / 10
        health, armor = me["health"] / 10, me["armor"] / 10
        ammo = min(1.0, me["ammo"] / 10) if me["ammo"] >= 0 else 1.0
        reload = min(1.0, me["since_shot"] / 40)
        hooked = float(me["hook"] != "")
        return (
            np.array([speed_x, foe_x, way_x, hook_x, foe_x * near, foe_vx * clear, shot_x * danger, math.copysign(1.0, speed_x), float(me["move"])]),
            np.array(
                [1.0, speed_y, ground, air, self.jumped, clear, near, foe_y, way_y, hook_y,
                 ahead, pull, health, armor, foe_vy * clear, shot_y * danger, danger, ammo,
                 reload, hooked, float(me["hook"] == "flying"), min(1.0, math.hypot(me["vx"], me["vy"]) / 15)]
            ),
        )

    def tick(self, view):
        if view["me"] is None:
            self.goal = None
            self.jumped = False
            return None
        me = view["me"]
        sideways, other = self.features(view)
        move, aim_x = self.sideways @ sideways
        values = self.other @ other
        jump, hook, fire, aim_y = values[:4]
        scores = values[4:].copy()
        for i, weapon in enumerate(me["weapons"]):
            if 1 <= weapon <= N_WEAPONS:
                scores[weapon - 1] += self.stick[weapon - 1] * float(weapon == me["weapon"])
        weapon = max(me["weapons"], key=lambda w: scores[w - 1] if 1 <= w <= N_WEAPONS else -1e9)
        self.jumped = bool(jump > 0.1 and not self.jumped)
        return {
            "move": 0 if abs(move) < 0.1 else move,
            "jump": self.jumped,
            "hook": hook > 0.1,
            "fire": fire > 0.1,
            "aim_x": aim_x,
            "aim_y": aim_y,
            "weapon": weapon,
        }


HIT, CLOSER, HEALTH = 0.25, 0.04, 0.03
PAIRS, SIGMA, RATE = 16, 0.3, 0.3
TURNS = 150
STAGE = 24
GENERATIONS = 50


def episode(env, params, rival, seed, turns):
    view = env.reset([rival], seed=seed, turns=turns)
    bot = Bot(env.info, params)
    reward, far, old_health, done = 0.0, None, None, False
    while not done:
        view, done, points = env.step(bot.tick(view))
        reward += HIT * view["hits"]
        if view["me"] is None:
            far = old_health = None
            continue
        health = view["me"]["health"] + view["me"]["armor"]
        if old_health is not None:
            reward += HEALTH * max(0, health - old_health)
        old_health = health
        if far is not None and abs(far - bot.far) < 8:
            reward += CLOSER * (far - bot.far)
        far = bot.far
    mine, other = view["scores"]
    return reward + mine["score"] - 0.5 * other["score"], points


def train(env, params):
    rng = np.random.default_rng(731)
    generation, wins = 0, []
    while True:
        if generation < STAGE:
            rivals = ("hunter",)
        elif generation < 2 * STAGE:
            rivals = ("hunter", "dummy")
        else:
            rivals = ("fighter", "fighter", "hunter", "dummy")
        seed = int(rng.integers(1 << 30))
        noise = rng.standard_normal((PAIRS, params.size))
        gain = np.zeros(PAIRS)
        for i, n in enumerate(noise):
            rival = rivals[(generation + i) % len(rivals)]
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
                f"points {np.mean(wins[-20 * PAIRS:]):.2f}, last rival {rival}"
            )
        if generation >= GENERATIONS:
            return params
