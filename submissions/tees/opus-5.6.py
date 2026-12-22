"""PPO with self-play for Teeworlds, in NumPy.

One network decides everything through separate heads: which goal to go for, moving, jumping, hooking,
firing, the weapon and corrections to the aim. All tees in a training match share it, so a simulated
turn gives experience for up to eight. Movement also learns from progress towards the chosen goal,
which has a critic of its own; the choice of the goal and the shooting only learn from the fight.
Where an enemy will be when a shot arrives is predicted by a regression on the motion seen so far.
"""

import math
import random
from collections import deque

import numpy as np

KINDS = ("foe", "health", "armor", "shotgun", "grenade")
HEADS = (("move", 3), ("jump", 2), ("hook", 6), ("fire", 2), ("weapon", 4), ("goal", 5))
SPANS, _at = [], 0
for _name, _n in HEADS:
    SPANS.append((_at, _at + _n))
    _at += _n
LOGITS, AIMS = _at, 2
HIDDEN = 96
GOAL_TURNS = 10  # a goal is kept this long
SPEED = {1: 1000.0, 2: 44.0, 3: 55.0, 4: 20.0, 5: 1000.0}  # units per tick, from the rules
RELOAD = {1: 6.0, 2: 6.0, 3: 25.0, 4: 25.0, 5: 40.0}
DAMAGE = [0, 2, 1, 1, 3, 3]  # roughly, per hit
HORIZONS = 8  # turns the motion predictor looks ahead
MOTION_X, MOTION_Y = 5, 7
FAR = 999


# ---------------------------------------------------------------------------------------- the map

RAYS = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
MIRROR = [4, 3, 2, 1, 0, 7, 6, 5]
GRIPS = [(math.cos(-math.pi * k / 16), math.sin(-math.pi * k / 16)) for k in range(1, 16)]


class Chart:
    """What can be worked out about a map once: distances, ways, rays. Shared by all bots."""

    def __init__(self, info):
        rows = info["map"]
        self.w, self.h = len(rows[0]), len(rows)
        self.cells = "".join(rows)
        self.free = [c == " " for c in self.cells]
        self.places = [
            (KINDS.index(p["kind"]), p["x"], p["y"], self.tile(p["x"], p["y"]))
            for p in info["pickups"]
            if p["kind"] in KINDS
        ]
        self.steps, self.ways, self.rays, self.grips = {}, {}, {}, {}
        self.rows, size, free = {}, len(self.cells), self.free
        self.beside = [
            [n for n in (i - self.w, i + 1, i - 1, i + self.w) if 0 <= n < size and free[n]]
            if free[i]
            else []
            for i in range(size)
        ]

    def tile(self, x, y):
        a, b = int(x // 32), int(y // 32)
        a = 0 if a < 0 else self.w - 1 if a >= self.w else a
        b = 0 if b < 0 else self.h - 1 if b >= self.h else b
        return b * self.w + a

    def distances(self, goal):
        found = self.steps.get(goal)
        if found is None:
            found = self.steps[goal] = [FAR] * len(self.cells)
            beside, edge, d = self.beside, [goal], 0
            found[goal] = 0
            while edge:
                d += 1
                ahead = []
                for here in edge:
                    for near in beside[here]:
                        if found[near] == FAR:
                            found[near] = d
                            ahead.append(near)
                edge = ahead
        return found

    def from_places(self, here):
        """Steps from every pickup."""
        found = self.rows.get(here)
        if found is None:
            found = self.rows[here] = [self.distances(p[3])[here] for p in self.places]
        return found

    def look(self, here):
        """Free distance in eight directions in tiles / 12, and whether something deadly is below."""
        found = self.rays.get(here)
        if found is None:
            x0, y0 = here % self.w * 32 + 16, here // self.w * 32 + 16
            out, deadly = [], []
            for dx, dy in RAYS:
                length, end = 12.0, " "
                for k in range(1, 49):
                    end = self.cells[self.tile(x0 + 8 * k * dx, y0 + 8 * k * dy)]
                    if end != " ":
                        length = k / 4
                        break
                out.append(length / 12)
                deadly.append(float(end == "x"))
            found = self.rays[here] = (
                out + deadly[1:4],
                [out[i] for i in MIRROR] + [deadly[3], deadly[2], deadly[1]],
            )
        return found

    def grip(self, here):
        """Where a hook thrown upwards would hold: (cos, sin, the tile before the wall)."""
        found = self.grips.get(here)
        if found is None:
            found = self.grips[here] = []
            x0, y0 = here % self.w * 32 + 16, here // self.w * 32 + 16
            for dx, dy in GRIPS:
                before = here
                for k in range(1, 46):
                    t = self.tile(x0 + 8 * k * dx, y0 + 8 * k * dy)
                    if self.cells[t] != " ":
                        if self.cells[t] == "#" and before != here:
                            found.append((dx, dy, before))
                        break
                    before = t
        return found

    def straight(self, a, b):
        w = self.w
        ax, ay, bx, by = a % w, a // w, b % w, b // w
        n = 2 * max(abs(ax - bx), abs(ay - by))
        for k in range(1, n):
            t = int(ay + (by - ay) * k / n + 0.5) * w + int(ax + (bx - ax) * k / n + 0.5)
            if not self.free[t]:
                return False
        return True

    def way(self, goal, here):
        """(x, y) of the furthest visible point on the way, and the hook that helps most."""
        key = goal * len(self.cells) + here
        found = self.ways.get(key)
        if found is None:
            steps, w = self.distances(goal), self.w
            path, at = [here], here
            for _ in range(9):
                d = steps[at] - 1
                if d < 0 or d >= FAR - 1:
                    break
                for near in (at - w, at + 1, at - 1, at + w):
                    if steps[near] == d:
                        at = near
                        break
                path.append(at)
            point = path[min(1, len(path) - 1)]
            for k in (9, 7, 5, 4, 3, 2):
                if k < len(path) and self.straight(here, path[k]):
                    point = path[k]
                    break
            best, gain = (0.0, 0.0), 1
            for dx, dy, before in self.grip(here):
                ahead = steps[here] - steps[before]
                if ahead > gain:
                    best, gain = (dx, dy), ahead
            found = self.ways[key] = (
                point % w * 32 + 16,
                point // w * 32 + 16,
                *best,
                min(gain - 1, 12) / 12,
            )
        return found


CHARTS = {}


def chart_of(info):
    name = info["map_name"]
    if name not in CHARTS:
        CHARTS[name] = Chart(info)
    return CHARTS[name]


# ------------------------------------------------------------------------------------- the player


def motion(chart, tee, ticks):
    """Inputs of the motion predictor for one tee, as (sideways, vertical)."""
    rays = chart.look(chart.tile(tee["x"], tee["y"]))[0]
    vx, vy, ground = tee["vx"], tee["vy"], tee["grounded"]
    go = vx * ticks
    side = rays[0] if go > 0 else rays[4]
    limit = max(0.0, side * 384 - 16)
    slide = min(go, limit) if go > 0 else max(go, -limit)
    fall = 0.0 if ground and vy >= 0 else vy * ticks + 0.25 * ticks * ticks
    low, high = max(0.0, rays[2] * 384 - 14), max(0.0, rays[6] * 384 - 14)
    drop = max(-high, min(low, fall))
    pull_x = pull_y = 0.0
    if tee["hook"] == "attached":
        pull_x, pull_y = tee["hook_x"] - tee["x"], tee["hook_y"] - tee["y"]
    return (
        (slide / 100, go / 100, tee["move"] * ticks / 10, vx * ground * ticks / 100, pull_x / 100),
        (
            drop / 100,
            vy * ticks / 100,
            0.1,
            0.1 * ground,
            0.1 * tee["air_jump"],
            pull_y / 100,
            vy * ground * ticks / 100,
        ),
    )


OBS = 106


class Bot:
    explore = False

    def __init__(self, info, params):
        self.net = [params[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")]
        self.lead_x, self.lead_y = params["motion_x"], params["motion_y"]
        self.chart, self.info = chart_of(info), info
        self.rng = random.Random(info["id"])
        self.taken = {}
        self.harm, self.fallen = [0.0] * info["players"], [0] * info["players"]
        self.foe, self.weapon = None, 2
        self.seen_foe = None  # tile where an enemy was last seen
        self.visits = [self.rng.random() - 200 for _ in self.chart.places]
        self.drop = params["drop"]
        self.me_id = info["id"]
        self.greedy, self.sharp = params["greedy"], params["sharp"]
        self.fresh()

    def fresh(self):
        self.goal, self.goal_tile, self.goal_left, self.goal_place = 0, None, 0, None
        self.jumped = self.held = self.fired = False
        self.alone = 0

    # What the network sees. Everything sideways is mirrored so that the enemy is on the right.
    def observe(self, view, me):
        chart, x, y = self.chart, me["x"], me["y"]
        self.here = here = chart.tile(x, y)
        turn = view["turn"]
        foe, second, best, runner = None, None, 1e9, 1e9
        crowd = 0
        for o in view["others"]:
            d = math.hypot(o["x"] - x, o["y"] - y)
            crowd += d < 500
            if not o["clear"]:
                d = d * 1.5 + 200
            if d < best:
                second, runner = foe, best
                foe, best = o, d
            elif d < runner:
                second, runner = o, d
        self.foe = foe

        # Which pickups are there, and how far is the nearest of each kind?
        there = {(p["x"], p["y"]) for p in view["pickups"]}
        near, spot = [FAR] * 5, [None] * 5
        row, taken = chart.from_places(here), self.taken
        for i, (kind, px, py, _) in enumerate(chart.places):
            if (px, py) not in there:
                if abs(px - x) < 900 and abs(py - y) < 700:
                    if i not in taken:
                        taken[i] = turn
                    continue
                if i in taken and turn - taken[i] < 150:
                    continue
            elif i in taken:
                del taken[i]
            d = row[i]
            if d < near[kind]:
                near[kind], spot[kind] = d, i
        foe_tile = None
        if foe:
            foe_tile = chart.tile(foe["x"], foe["y"])
            if chart.free[foe_tile]:
                near[0], spot[0] = chart.distances(foe_tile)[here], -1
                self.seen_foe = foe_tile
        for i, d in enumerate(row):
            if d < 12:
                self.visits[i] = turn
        if spot[0] is None:
            # Nobody in sight: "foe" then means where one was last, or the place not seen for longest.
            old = self.seen_foe
            if old is not None and chart.distances(old)[here] < 5:
                old = self.seen_foe = None
            if old is None:
                i = min(range(len(row)), key=self.visits.__getitem__)
                old = chart.places[i][3]
            if chart.distances(old)[here] < FAR:
                near[0], spot[0], foe_tile = chart.distances(old)[here], -1, old
        self.foe_tile = foe_tile
        self.alone = 0 if foe else min(100, self.alone + 1)
        self.near, self.spot = near, spot

        # Is it time for a new goal?
        self.goal_left -= 1
        if self.goal == 0:
            if spot[0] is None:
                self.goal_left = 0
            else:
                self.goal_tile = foe_tile
        elif self.goal_place not in spot:
            self.goal_left = 0
        self.choose = self.goal_left <= 0

        s = 1.0
        if foe and foe["x"] < x:
            s = -1.0
        self.s = s
        weapon, armed = me["weapon"], me["weapons"]
        rays = chart.look(here)[0 if s > 0 else 1]
        hook = me["hook"]
        ammo = me["ammo"]
        out = [
            1.0,
            s * me["vx"] / 10,
            me["vy"] / 10,
            float(me["grounded"]),
            float(me["air_jump"]),
            float(self.jumped),
            float(self.held),
            float(hook == "flying"),
            float(hook == "attached"),
            s * (me["hook_x"] - x) / 300 if hook else 0.0,
            (me["hook_y"] - y) / 300 if hook else 0.0,
            float(me["hooked"] >= 0),
            me["health"] / 10,
            me["armor"] / 10,
            float(me["health"] + me["armor"] <= 4),
            float(weapon == 1),
            float(weapon == 2),
            float(weapon == 3),
            float(weapon == 4),
            1.0 if ammo < 0 else ammo / 10,
            float(ammo == 0),
            float(3 in armed),
            float(4 in armed),
            min(1.0, me["since_shot"] / RELOAD[weapon]),
            s * ((x % 32) / 16 - 1),
            (y % 32) / 16 - 1,
            *rays,
        ]
        # The enemy: 34 numbers.
        if foe:
            dx, dy = foe["x"] - x, foe["y"] - y
            dist = math.hypot(dx, dy) + 1e-3
            ux, uy = dx / dist, dy / dist
            clear = float(foe["clear"])
            facing = math.cos(foe["aim"]) * -ux + math.sin(foe["aim"]) * -uy
            fw = foe["weapon"]
            fh = foe["hook"]
            self.dist = dist
            out += [
                1.0,
                clear,
                s * dx / 400,
                dy / 400,
                s * ux,
                uy,
                dist / 500,
                math.exp(-dist / 60),
                math.exp(-dist / 200),
                clear * math.exp(-dist / 200),
                float(dist < 70),
                s * foe["vx"] / 10,
                foe["vy"] / 10,
                float(foe["grounded"]),
                float(foe["air_jump"]),
                float(fw == 1),
                float(fw == 2),
                float(fw == 3),
                float(fw == 4),
                max(0.0, facing) ** 8,
                float(foe["hooked"] == self.me_id),
                float(fh == "attached"),
                float(me["hooked"] == foe["id"]),
                min(1.0, foe["since_shot"] / 25),
                float(weapon == 4) * dist / 400,
                float(weapon == 4) * uy,
                float(weapon == 3) * dist / 400,
                float(weapon == 1) * float(dist < 70),
                min(1.5, self.harm[foe["id"]] / 10),
                min(near[0], 40) / 40,
            ]
        else:
            self.dist = 0.0
            out += [0.0] * 29
            out.append(min(near[0], 40) / 40)
        if second:
            dx, dy = second["x"] - x, second["y"] - y
            d = math.hypot(dx, dy) + 1
            out += [s * dx / d, dy / d, math.exp(-d / 200), float(second["clear"])]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
        out += [crowd / 3, self.info["players"] / 8, self.alone / 50]
        # The shot that will come closest.
        danger, threat = (0.0, 0.0, 0.0, 0.0, 0.0), 0.0
        for shot in view["shots"]:
            rx, ry, vx, vy = shot["x"] - x, shot["y"] - y, shot["vx"], shot["vy"]
            speed = vx * vx + vy * vy + 1e-3
            when = -(rx * vx + ry * vy) / speed
            if 0 < when < 25:
                miss = math.hypot(rx + vx * when, ry + vy * when)
                reach = 120.0 if shot["weapon"] == 4 else 50.0
                if miss < reach:
                    t = (1 - miss / reach) * (1 - when / 25)
                    if t > threat:
                        r = math.hypot(rx, ry) + 1
                        threat = t
                        danger = (t, s * rx / r, ry / r, 1 - when / 25, float(shot["weapon"] == 4))
        out += danger
        # Pickups: how near, whether any.
        out += [math.exp(-d / 12) for d in near]
        assert len(out) + 16 <= OBS, len(out)
        self.body = out

    def pick_goal(self, goal):
        self.goal, self.goal_left = goal, GOAL_TURNS
        self.goal_place = self.spot[goal]
        if goal:
            self.goal_tile = self.chart.places[self.goal_place][3]
        else:
            self.goal_tile = self.foe_tile

    def direct(self, me):
        """The rest of what the network sees: the way to the goal."""
        s, here = self.s, self.here
        out = [0.0] * 5
        out[self.goal] = 1.0
        goal = self.goal_tile
        if goal is None or not self.chart.free[goal]:
            self.way, self.steps = (0.0, 0.0, 0.0, 0.0, 0.0), 0
            return out + [0.0] * 11
        px, py, hx, hy, gain = self.chart.way(goal, here)
        dx, dy = px - me["x"], py - me["y"]
        self.steps = steps = self.chart.distances(goal)[here]
        d = math.hypot(dx, dy) + 1
        self.way = (dx, dy, hx, hy, gain)
        return out + [
            s * dx / d,
            dy / d,
            s * max(-1.0, min(1.0, dx / 32)),
            max(-1.0, min(1.0, dy / 32)),
            s * dx / 200,
            dy / 200,
            s * hx,
            hy,
            gain,
            min(steps, 40) / 40,
            math.exp(-steps / 4),
        ]

    def draw(self, logits, head, allowed=None):
        """Sample from a head of the network."""
        a, b = SPANS[head]
        if head == 5 and not self.explore:
            logits = [v * self.sharp for v in logits]  # surer of its goals than in training
        best = max(logits[a:b])
        if allowed is None:
            weights = [math.exp(v - best) for v in logits[a:b]]
        else:
            best = max(logits[a + i] for i in range(b - a) if allowed[i])
            weights = [
                math.exp(logits[a + i] - best) if allowed[i] else 0.0 for i in range(b - a)
            ]
        if head in self.greedy and not self.explore:
            return weights.index(max(weights))
        r = self.rng.random() * sum(weights)
        for i, v in enumerate(weights):
            r -= v
            if r < 0:
                return i
        return weights.index(max(weights))

    def think(self, x):
        w1, b1, w2, b2, w3, b3 = self.net
        h = np.tanh(np.tanh(x @ w1 + b1) @ w2 + b2)
        return (h @ w3 + b3).tolist()

    def expect(self, foe, ticks):
        """Where the enemy will have moved in so many ticks, by the learned regression."""
        if ticks < 0.5:
            return 0.0, 0.0
        h = min(ticks / 5, HORIZONS) - 1
        k = max(0, min(HORIZONS - 2, int(h)))
        f = max(0.0, h - k)
        mx, my = motion(self.chart, foe, ticks)
        ax, bx, ay, by = self.lead_x[k], self.lead_x[k + 1], self.lead_y[k], self.lead_y[k + 1]
        px = sum((a + (b - a) * f) * v for a, b, v in zip(ax, bx, mx))
        py = sum((a + (b - a) * f) * v for a, b, v in zip(ay, by, my))
        return 100 * px, 100 * py

    def tick(self, view):
        me = view["me"]
        if view["hits"] and self.foe:
            self.harm[self.foe["id"]] += DAMAGE[self.weapon] * view["hits"]
        for i, score in enumerate(view["scores"]):
            if score["deaths"] > self.fallen[i]:
                self.fallen[i], self.harm[i] = score["deaths"], 0.0
        if not me:
            self.fresh()
            return None
        self.observe(view, me)
        x = np.zeros(OBS, np.float32)
        body = self.body
        n = len(body)
        x[:n] = body
        goals = None
        if self.choose:
            goals = [p is not None for p in self.spot]
            if not any(goals):
                goals = [True, False, False, False, False]
            # The choice is made from what is seen without a goal.
            logits = self.think(x)
            self.pick_goal(self.draw(logits, 5, goals))
            x_goal = x.copy()
        else:
            x_goal = None
        x[n : n + 16] = self.direct(me)
        logits = self.think(x)
        s = self.s
        move = self.draw(logits, 0)
        jump = self.draw(logits, 1)
        hook = self.draw(logits, 2)
        fire = self.draw(logits, 3)
        armed = me["weapons"]
        ready = [True, True, 3 in armed, 4 in armed]
        weapon = self.draw(logits, 4, ready)

        foe = self.foe
        a, b = logits[LOGITS], logits[LOGITS + 1]
        if self.explore:
            a += self.rng.gauss(0, 1) * SIGMA[0]
            b += self.rng.gauss(0, 1) * SIGMA[1]
        throw = hook > 0 and not self.held
        aimed = False
        if throw and hook == 1 and self.way[4] > 0:
            ax, ay = self.way[2], self.way[3]
        elif throw and hook == 2 and foe:
            ax, ay = foe["x"] - me["x"], foe["y"] - me["y"]
        elif throw and hook > 2:
            ax, ay = ((0.7, -0.7), (0.0, -1.0), (-0.7, -0.7))[hook - 3]
            ax *= s
        else:
            if throw:  # nothing to hold on to
                hook = 0
            if foe:
                px, py = self.expect(foe, self.dist / SPEED[weapon + 1])
                lead = 1 + 0.3 * a
                ax = foe["x"] - me["x"] + lead * px
                ay = foe["y"] - me["y"] + lead * py
                ay -= self.drop[weapon + 1] * (math.hypot(ax, ay) / SPEED[weapon + 1]) ** 2
                turn = 0.1 * b * s
                c, d = math.cos(turn), math.sin(turn)
                ax, ay = ax * c - ay * d, ax * d + ay * c
                aimed = bool(fire)
            else:
                ax, ay = self.way[0], self.way[1]
        if self.explore:
            self.note(x, x_goal, (move, jump, hook, fire, weapon, self.goal), ready, goals, a, b, aimed)
        self.jumped = bool(jump)
        self.held = hook > 0
        self.weapon = me["weapon"]
        return {
            "move": (move - 1) * s,
            "jump": jump,
            "hook": int(hook > 0),
            "fire": fire,
            "weapon": weapon + 1 if weapon + 1 != me["weapon"] else 0,
            "aim_x": ax,
            "aim_y": ay,
        }


# --------------------------------------------------------------------------------------- learning

SIGMA = [0.6, 0.6]
C = {
    "kill": 1.0, "death": 1.0, "suicide": 1.0, "hit": 0.15, "hurt": 0.16, "heal": 0.03, "gun": 0.2,
    "gamma": 0.99, "lam": 0.8, "lam_goal": 0.96, "gamma_nav": 0.95, "nav": 1.0, "batch": 12000, "epochs": 4, "mini": 1024,
    "lr": 1e-3, "seed": 0, "clip": 0.2, "entropy": 0.01, "entropy_end": 0.002,
}  # fmt: skip


def init_params():
    rng = np.random.default_rng(0)

    def layer(a, b, gain):
        q = np.linalg.qr(rng.standard_normal((max(a, b), max(a, b))))[0][:a, :b]
        return (q * gain).astype(np.float32)

    p = {
        "w1": layer(OBS, HIDDEN, 1.4), "b1": np.zeros(HIDDEN, np.float32),
        "w2": layer(HIDDEN, HIDDEN, 1.4), "b2": np.zeros(HIDDEN, np.float32),
        "w3": layer(HIDDEN, LOGITS + AIMS, 0.01), "b3": np.zeros(LOGITS + AIMS, np.float32),
        "motion_x": np.zeros((HORIZONS, MOTION_X)).tolist(),
        "motion_y": np.zeros((HORIZONS, MOTION_Y)).tolist(),
        "drop": [0.0] * 6,
        "greedy": (3, 4),
        "sharp": 2.5,
    }  # fmt: skip
    return p


class Memory:
    """Finished stretches of play."""

    def __init__(self):
        self.parts, self.size = [], 0
        self.seen = [[] for _ in range(HORIZONS)]  # for the motion predictor
        self.falls = [[0.0, 0.0] for _ in range(6)]
        self.stats = {}

    def count(self, key, value=1.0):
        self.stats[key] = self.stats.get(key, 0.0) + value


class Pupil(Bot):
    """The same player, exploring and taking notes."""

    explore = True

    def __init__(self, info, params, memory):
        super().__init__(info, params)
        self.rng = random.Random(memory.rng.random())
        self.memory = memory
        self.steps_taken, self.last = [], None
        self.flying = []
        self.trail = deque(maxlen=HORIZONS + 1)

    def note(self, x, x_goal, acts, ready, goals, a, b, aimed):
        self.pending = [x, x_goal, acts, ready, goals, a, b, aimed]

    def tick(self, view):
        me, last = view["me"], self.last
        scores = view["scores"][self.me_id]
        self.before = (self.steps, self.goal, self.goal_place) if last else None
        act = super().tick(view)
        if last:
            r = C["hit"] * DAMAGE[last["weapon"]] * view["hits"] + C["kill"] * (scores["kills"] - last["kills"])
            if scores["score"] - last["score"] < scores["kills"] - last["kills"]:
                r -= C["suicide"]
                self.memory.count("suicides")
            nav = 0.0
            self.memory.count("kills", scores["kills"] - last["kills"])
            self.memory.count("hits", view["hits"])
            if me:
                change = me["health"] + me["armor"] - last["life"]
                r += change * (C["heal"] if change > 0 else C["hurt"])
                new = len(me["weapons"]) - last["armed"]
                if new > 0:
                    r += C["gun"] * new
                    self.memory.count("guns", new)
                steps, goal, place = self.before
                if last["tile"] is not None and (goal or steps > 6):
                    now = self.chart.distances(last["tile"])[self.here]
                    if abs(now - steps) < 10:
                        nav = 0.1 * (steps - now)
                        self.memory.count("progress", steps - now)
                    if goal and now <= 1 and steps > 1:
                        nav += 0.2
                    self.memory.count("travel")
            else:
                r -= C["death"]
                self.memory.count("deaths")
            self.steps_taken.append((*self.taken_step, r, nav))
            if not me:
                self.finish(None)
        if not me:
            self.last = None
            self.trail.clear()
            return act
        self.taken_step = self.pending
        self.last = {
            "kills": scores["kills"], "score": scores["score"], "life": me["health"] + me["armor"],
            "weapon": me["weapon"], "armed": len(me["weapons"]), "tile": self.goal_tile,
        }  # fmt: skip
        if view["turn"] % 9 == 0:
            self.watch(view)
        elif self.trail:
            self.watch(view, False)
        return act

    def watch(self, view, start=True):
        """Collect how the enemies move, and how shots fall."""
        for a in self.flying:
            for b in view["shots"]:
                if a["weapon"] == b["weapon"] and abs(a["x"] + 5 * a["vx"] - b["x"]) < 3:
                    fall = b["y"] - a["y"] - 5 * a["vy"]
                    if abs(fall) < 30:
                        sums = self.memory.falls[a["weapon"]]
                        sums[0] += fall / 25
                        sums[1] += 1
                    break
        self.flying = view["shots"]
        tees = {o["id"]: o for o in view["others"]}
        for age, old in enumerate(reversed(self.trail), 1):
            if old and age <= HORIZONS and (age + view["turn"]) % 2:
                for i, o in old.items():
                    n = tees.get(i)
                    if n:
                        dx, dy = n["x"] - o["x"], n["y"] - o["y"]
                        if abs(dx) < 80 * age + 50 and abs(dy) < 130 * age + 50:
                            mx, my = motion(self.chart, o, 5 * age)
                            self.memory.seen[age - 1].append((*mx, *my, dx / 100, dy / 100))
        self.trail.append(tees if start else None)

    def finish(self, after):
        """End a stretch; `after` is what the critic should judge the future by."""
        if self.steps_taken:
            self.memory.parts.append((self.steps_taken, after))
            self.memory.size += len(self.steps_taken)
        self.steps_taken = []

    def close(self):
        if self.last:
            self.finish(self.taken_step[0])
        self.last = None


class Adam:
    def __init__(self, params, keys):
        self.p, self.keys, self.t = params, keys, 0
        self.m = {k: np.zeros_like(params[k]) for k in keys}
        self.v = {k: np.zeros_like(params[k]) for k in keys}

    def step(self, grads, lr, limit=0.5):
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, limit / (norm + 1e-8))
        self.t += 1
        fix = lr * math.sqrt(1 - 0.999**self.t) / (1 - 0.9**self.t)
        for k, g in grads.items():
            g = g * scale
            self.m[k] += 0.1 * (g - self.m[k])
            self.v[k] += 0.001 * (g * g - self.v[k])
            self.p[k] -= (fix * self.m[k] / (np.sqrt(self.v[k]) + 1e-6)).astype(np.float32)


NET = ("w1", "b1", "w2", "b2", "w3", "b3")


def forward(p, x):
    h1 = np.tanh(x @ p["w1"] + p["b1"])
    h2 = np.tanh(h1 @ p["w2"] + p["b2"])
    return h1, h2, h2 @ p["w3"] + p["b3"]


def backward(p, x, h1, h2, g):
    d2 = (g @ p["w3"].T) * (1 - h2 * h2)
    d1 = (d2 @ p["w2"].T) * (1 - h1 * h1)
    return {
        "w3": h2.T @ g, "b3": g.sum(0), "w2": h1.T @ d2, "b2": d2.sum(0), "w1": x.T @ d1, "b1": d1.sum(0),
    }  # fmt: skip


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class PPO:
    def __init__(self, params):
        rng = np.random.default_rng(1)
        self.rng, self.p = rng, params
        self.actor = Adam(params, NET)
        wide = 128
        self.q = {
            "w1": (rng.standard_normal((OBS, wide)) / 8).astype(np.float32), "b1": np.zeros(wide, np.float32),
            "w2": (rng.standard_normal((wide, wide)) / 8).astype(np.float32), "b2": np.zeros(wide, np.float32),
            "w3": np.zeros((wide, 2), np.float32), "b3": np.zeros(2, np.float32),
        }  # fmt: skip
        self.critic = Adam(self.q, NET)
        self.sums_x = [np.zeros((MOTION_X, MOTION_X + 1)) for _ in range(HORIZONS)]
        self.falls = np.zeros((6, 2))
        self.sums_y = [np.zeros((MOTION_Y, MOTION_Y + 1)) for _ in range(HORIZONS)]

    def predictor(self, memory):
        self.falls += memory.falls
        self.p["drop"][:] = (self.falls[:, 0] / (self.falls[:, 1] + 5)).tolist()
        for h, rows in enumerate(memory.seen):
            if len(rows) > 50:
                d = np.array(rows)
                x, y = d[:, :MOTION_X], d[:, MOTION_X : MOTION_X + MOTION_Y]
                self.sums_x[h] += x.T @ np.c_[x, d[:, -2]]
                self.sums_y[h] += y.T @ np.c_[y, d[:, -1]]
            sx, sy = self.sums_x[h], self.sums_y[h]
            self.p["motion_x"][h] = np.linalg.solve(sx[:, :-1] + np.eye(MOTION_X), sx[:, -1]).tolist()
            self.p["motion_y"][h] = np.linalg.solve(sy[:, :-1] + np.eye(MOTION_Y), sy[:, -1]).tolist()

    def advantages(self, parts, x, ends):
        v = forward(self.q, x)[2]
        after = forward(self.q, ends)[2]
        adv = np.zeros_like(v)
        at = 0
        gammas = np.array([C["gamma"], C["gamma_nav"]])
        far = np.zeros(len(v))  # the fight again, with longer credit, for choosing goals
        for i, (steps, end) in enumerate(parts):
            follow = after[i] if end is not None else np.zeros(2)
            run, long = np.zeros(2), 0.0
            for k in range(len(steps) - 1, -1, -1):
                value = v[at + k]
                delta = np.array(steps[k][-2:]) + gammas * follow - value
                run = delta + gammas * C["lam"] * run
                adv[at + k] = run
                far[at + k] = long = delta[0] + C["gamma"] * C["lam_goal"] * long
                follow = value
            at += len(steps)
        return adv, adv + v, far

    def learn(self, memory, progress):
        parts = memory.parts
        rows = [s for steps, _ in parts for s in steps]
        n = len(rows)
        x = np.stack([r[0] for r in rows])
        blank = np.zeros(OBS, np.float32)
        ends = np.stack([e if e is not None else blank for _, e in parts])
        adv, target, far = self.advantages(parts, x, ends)
        target = target.astype(np.float32)
        adv = (adv - adv.mean(0)) / (adv.std(0) + 1e-6)
        main, nav = adv[:, 0], adv[:, 1]
        moving = main + C["nav"] * (1 - 0.6 * progress) * nav
        moving /= moving.std() + 1e-6
        acts = np.array([r[2] for r in rows])
        ready = np.array([r[3] for r in rows])
        aims = np.array([[r[5], r[6]] for r in rows], np.float32)
        aimed = np.array([r[7] for r in rows], np.float32)

        # The goal was chosen from another view, so these choices are rows of their own.
        picks = [i for i, r in enumerate(rows) if r[1] is not None]
        gx = np.stack([rows[i][1] for i in picks])
        goals = np.array([rows[i][4] for i in picks])
        gact, gadv = acts[picks, 5], far[picks]
        gadv = (gadv - gadv.mean()) / (gadv.std() + 1e-6)

        self.masks = {4: ready}
        old = self.chances(x, acts, ready)
        gold = self.goal_chances(gx, goals, gact)
        zold = forward(self.p, x)[2][:, LOGITS:]
        sigma = np.array(SIGMA, np.float32)
        lr = C["lr"] * (1 - 0.85 * progress)
        bonus = C["entropy"] + (C["entropy_end"] - C["entropy"]) * progress
        shares = [moving, moving, moving, main, main]
        kl = 0.0
        every = max(1, n // C["mini"])
        for _ in range(C["epochs"]):
            order = self.rng.permutation(n)
            gorder = self.rng.permutation(len(picks))
            for part, gpart in zip(np.array_split(order, every), np.array_split(gorder, every)):
                xb = x[part]
                m = len(part)
                h1, h2, z = forward(self.p, xb)
                g = np.zeros_like(z)
                for head in range(5):
                    a, b = SPANS[head]
                    zh = z[:, a:b]
                    if head == 4:
                        zh = np.where(ready[part], zh, -1e9)
                    kl += self.push(g, zh, a, b, acts[part, head], old[part, head], shares[head][part], bonus)
                # Aiming: a normal distribution around what the network says.
                mean = z[:, LOGITS:]
                off = aims[part] - mean
                logp = -0.5 * ((off / sigma) ** 2).sum(1)
                was = -0.5 * (((aims[part] - zold[part]) / sigma) ** 2).sum(1)
                ratio = np.exp(np.clip(logp - was, -5, 5))
                gain = main[part]
                use = ((ratio < 1 + C["clip"]) | (gain < 0)) & ((ratio > 1 - C["clip"]) | (gain > 0))
                g[:, LOGITS:] = -(gain * ratio * use * aimed[part])[:, None] * off / sigma**2
                grads = backward(self.p, xb, h1, h2, (g / m).astype(np.float32))
                if len(gpart):
                    xg = gx[gpart]
                    h1, h2, z = forward(self.p, xg)
                    g = np.zeros_like(z)
                    a, b = SPANS[5]
                    zh = np.where(goals[gpart], z[:, a:b], -1e9)
                    self.push(g, zh, a, b, gact[gpart], gold[gpart], gadv[gpart], bonus)
                    more = backward(self.p, xg, h1, h2, (0.3 * g / len(gpart)).astype(np.float32))
                    grads = {k: grads[k] + more[k] for k in grads}
                self.actor.step(grads, lr)
                h1, h2, v = forward(self.q, xb)
                self.critic.step(backward(self.q, xb, h1, h2, (v - target[part]) / m), 1.5 * lr, 1.0)
        spread = 1 - ((target - forward(self.q, x)[2]) ** 2).mean(0) / (target.var(0) + 1e-9)
        return kl / (C["epochs"] * every * 5), spread

    def push(self, g, z, a, b, act, old, gain, bonus):
        """Add one head's gradient."""
        lp = log_softmax(z)
        p = np.exp(lp)
        lp = np.maximum(lp, -30)
        at = np.arange(len(act))
        diff = lp[at, act] - old
        ratio = np.exp(np.clip(diff, -5, 5))
        use = ((ratio < 1 + C["clip"]) | (gain < 0)) & ((ratio > 1 - C["clip"]) | (gain > 0))
        w = gain * ratio * use
        entropy = -(p * lp).sum(1, keepdims=True)
        d = w[:, None] * p + bonus * p * (lp + entropy)
        d[at, act] -= w
        g[:, a:b] = d
        return float(-diff.mean())

    def chances(self, x, acts, ready):
        z = forward(self.p, x)[2]
        out = np.zeros((len(x), 5), np.float32)
        at = np.arange(len(x))
        for head in range(5):
            a, b = SPANS[head]
            zh = np.where(ready, z[:, a:b], -1e9) if head == 4 else z[:, a:b]
            out[:, head] = log_softmax(zh)[at, acts[:, head]]
        return out

    def goal_chances(self, gx, goals, gact):
        a, b = SPANS[5]
        z = np.where(goals, forward(self.p, gx)[2][:, a:b], -1e9)
        return log_softmax(z)[np.arange(len(gx)), gact]


# Who else is in a training match: names of house bots, and "me" for the learner itself.
MATCHES = [
    ("me",), ("me",) * 3, ("fighter",), ("me",) * 5 + ("fighter",), ("me",) * 7, ("me", "me", "fighter"),
    ("me",), ("me",) * 4 + ("hunter",), ("dummy",),
]  # fmt: skip
LENGTH = 200


def train(env, params):
    rng = random.Random(C["seed"])
    ticks, seconds = env.ticks_left, env.seconds_left
    ppo = PPO(params)
    average = {k: params[k].copy() for k in NET}
    count, results, lines, total = 0, {}, 0, 0
    memory = Memory()
    memory.rng = rng
    updates = 0
    while True:
        progress = max(1 - env.ticks_left / ticks, 1 - env.seconds_left / seconds)
        SIGMA[:] = [0.6 - 0.3 * progress] * 2
        rivals = MATCHES[count % len(MATCHES)]
        count += 1
        pupils = []

        def pupil(info):
            pupils.append(Pupil(info, params, memory))
            return pupils[-1]

        view = env.reset([pupil if r == "me" else r for r in rivals], turns=LENGTH)
        first = pupil(env.info)
        done = False
        while not done:
            view, done, points = env.step(first.tick(view))
        for p in pupils:
            p.close()
        if "me" not in rivals:
            name = rivals[-1]
            results[name] = 0.95 * results.get(name, 0.0) + 0.05 * points
        if memory.size >= C["batch"]:
            ppo.predictor(memory)
            kl, spread = ppo.learn(memory, progress)
            updates += 1
            total += memory.size
            keep = min(0.97, updates / (updates + 9))
            for k in NET:
                average[k] += (1 - keep) * (params[k] - average[k])
            if updates % 5 == 0:
                env.save({**params, **average})
            if progress * 28 > lines:
                lines += 1
                n = memory.size / 600  # per tee and minute
                s = memory.stats
                env.log(
                    f"{progress:.2f} steps {total} kl {kl:.4f} fit {spread[0]:.2f} {spread[1]:.2f} points "
                    + " ".join(f"{k} {v:.2f}" for k, v in results.items())
                    + " per minute: "
                    + " ".join(f"{k} {v / n:.2f}" for k, v in s.items() if k not in ("travel", "progress"))
                    + f" drop {params['drop'][4]:.2f} speed {s.get('progress', 0) / max(1, s.get('travel', 0)):.2f}"
                )
            memory = Memory()
            memory.rng = rng
