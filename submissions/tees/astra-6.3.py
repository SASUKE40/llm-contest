"""Hierarchical policy search for Tees.

The learned motor follows waypoints. Two more linear policies rank destinations
and (target, weapon) pairs. Training alternates optimizing these small policies
and evaluates the resulting checkpoints in a separate tournament.
"""

import math
from functools import lru_cache

import numpy as np


# A zero score for all actions gives a stationary, non-firing initial policy.
def init_params():
    return {"motor": np.zeros(16), "combat": np.zeros(13), "goals": np.zeros(15)}


WEAPONS = {"shotgun": 3, "grenade": 4, "laser": 5}
RAYS = [(math.cos(i * math.pi / 12), math.sin(i * math.pi / 12)) for i in range(24)]


def cell(obj):
    return int(obj["x"]) // 32, int(obj["y"]) // 32


def center(t):
    return t[0] * 32 + 16, t[1] * 32 + 16


class Arena:
    """Visibility graph on the corners of the configuration space of a tee."""

    def __init__(self, rows, items):
        self.rows = rows
        tiles = [(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == " "]
        self.index = index = {t: i for i, t in enumerate(tiles)}
        corners = [
            t
            for t in tiles
            for x, y in [t]
            if any(
                (x + a, y) in index and (x, y + b) in index and (x + a, y + b) not in index
                for a in (-1, 1)
                for b in (-1, 1)
            )
        ]
        nodes = list(dict.fromkeys(corners + list(items)))
        self.nodes = {t: i for i, t in enumerate(nodes)}
        self.xy = list(map(center, nodes))
        self.n = len(corners)

        # Rectangular runs of wall, expanded by the player's collision box.
        rects = {}
        for y, row in enumerate(rows):
            a = 0
            while a < len(row):
                if row[a] == " ":
                    a += 1
                    continue
                b = a + 1
                while b < len(row) and row[b] != " ":
                    b += 1
                start = rects.pop((a, b, y), y)
                rects[a, b, y + 1] = start
                a = b

        tx, ty = np.array(list(map(center, tiles)), dtype=np.float32).T[:, :, None]
        nx, ny = np.array(self.xy, dtype=np.float32).T
        dx, dy = nx - tx, ny - ty
        lengths = np.hypot(dx, dy)
        ix, iy = 1 / (dx + 1e-5), 1 / (dy + 1e-5)
        for (a, b, d), c in rects.items():
            x1, x2 = (32 * a - 14 - tx) * ix, (32 * b + 14 - tx) * ix
            y1, y2 = (32 * c - 14 - ty) * iy, (32 * d + 14 - ty) * iy
            enter = np.maximum(np.minimum(x1, x2), np.minimum(y1, y2))
            leave = np.minimum(np.maximum(x1, x2), np.maximum(y1, y2))
            lengths[(enter < leave) & (enter < 1) & (leave > 0)] = 1e5
        # Floyd-Warshall on just the corner graph. Link every air tile to
        # that graph to cache distances and the first step to each pickup.
        self.visible = lengths[:, : self.n].copy()
        self.visible[self.visible == 0] = 1e5
        graph = lengths[[index[t] for t in nodes]]
        for k in range(self.n):
            graph = np.minimum(graph, graph[:, k : k + 1] + graph[k])
        nxt = np.broadcast_to(np.arange(len(nodes)), lengths.shape).copy()
        for k in range(self.n):
            via = self.visible[:, k : k + 1] + graph[k]
            nxt[via < lengths - 0.1] = k
            np.minimum(lengths, via, out=lengths)
        self.dist = lengths.tolist()
        self.next = nxt.tolist()
        self.cost = lengths[:, : self.n].copy()
        self.anchors = {}

    def grips(self, tile):
        if tile in self.anchors:
            return self.anchors[tile]
        x, y = center(tile)
        grips = []
        for a, b in RAYS:
            for r in range(16, 381, 12):
                tx, ty = int(x + a * r) // 32, int(y + b * r) // 32
                if not (0 <= ty < len(self.rows) and 0 <= tx < len(self.rows[ty])):
                    break
                terrain = self.rows[ty][tx]
                if terrain != " ":
                    if terrain == "#" and r > 42:
                        grips.append((a, b, r))
                    break
        self.anchors[tile] = grips
        return grips


@lru_cache(None)
def arena(rows, items):
    return Arena(rows, items)


def sign(x):
    return 1 if x > 0 else -1 if x < 0 else 0


class Bot:
    def __init__(self, info, params):
        self.motor = params["motor"].tolist()
        self.combat = params["combat"].tolist()
        self.goals = params["goals"].tolist()
        items = info["pickups"]
        self.arena = arena(tuple(info["map"]), tuple(map(cell, items)))
        self.items = [(self.arena.nodes[cell(p)], p["kind"], p["x"], p["y"]) for p in items]
        self.taken = {}
        self.visited = {}
        self.memory = {}
        self.deaths = {}
        self.goal = None
        self.jumping = self.hooking = False
        self.age = 0
        self.empty = set()

    def navigate(self, me, goal, here):
        """The first corner on the route and the unit tangent after it."""
        m = self.arena
        if isinstance(goal, int):
            k = m.next[here][goal]
            x, y = m.xy[k]
            j = m.next[m.index[x // 32, y // 32]][goal]
            u, v = m.xy[j]
        else:
            x, y = goal["x"], goal["y"]
            u, v = x, y
            there = m.index.get(cell(goal))
            if there is not None and not goal["clear"]:
                k = int((m.visible[here] + m.cost[there]).argmin())
                x, y = m.xy[k]
                if (u - x) ** 2 + (v - y) ** 2 < (m.cost[there, k] - 1) ** 2:
                    u, v = x, y
        a, b = u - x, v - y
        length = max(1, math.hypot(a, b))
        return x - me["x"], y - me["y"], a / length, b / length

    def motion(self, me, way, tile):
        # Horizontal reflection equivariance. The hook is a discrete choice
        # between visible surfaces, retaining a grip, and releasing the button.
        dx, dy, a, b = way
        vx, vy = me["vx"], me["vy"]
        w = self.motor
        d = math.hypot(dx, dy) + 1
        blend = max(0, 1 - d / 140)
        x = dx + w[0] * 48 * blend * a
        y = dy + w[0] * 48 * blend * b
        steering = w[1] * max(-1, min(1, x / 50)) + w[2] * vx / 10 + w[3] * vx / 10 * blend
        move = sign(steering) if abs(steering) > 0.15 else 0
        ground = me["grounded"]
        jump = (
            not self.jumping
            and (ground or me["air_jump"])
            and w[4]
            + w[5] * max(-1, min(1, -y / 70))
            + w[6] * vy / 12
            + w[7] * ground
            + w[8] * (abs(vx) < 1)
            > 0
        )
        ax, ay = x, y
        value = 0
        if me["hook"] == "attached":
            hx, hy = me["hook_x"] - me["x"], me["hook_y"] - me["y"]
            r = math.hypot(hx, hy) + 1
            choices = ((hx / r, hy / r, r),)
        elif self.hooking:
            choices = ()
        else:
            choices = self.arena.grips(tile)
        length = math.hypot(x, y) + 1
        ux, uy = x / length, y / length
        for hx, hy, r in choices:
            align = ux * hx + uy * hy
            progress = (length - math.hypot(x - r * hx, y - r * hy)) / r
            score = (
                w[9]
                + w[10] * align
                + w[11] * progress
                + w[12] * hy
                + w[13] * (vx * hx + vy * hy) / 14
                + w[14] * (r < 58)
                + w[15] * self.hooking
            )
            if score > value:
                value = score
                ax, ay = hx, hy
        return move, jump, value > 0, ax, ay

    def destination(self, view, me, here):
        """Rank usable items, exploration sites and remembered opponents."""
        w = self.goals
        now = view["turn"]
        x, y = me["x"], me["y"]
        weps = me["weapons"]
        rich = 3 in weps or 5 in weps
        live = {(p["x"], p["y"]) for p in view["pickups"]}
        m = self.arena
        dist = m.dist[here]
        best, target, key = -math.inf, None, None
        for k, kind, u, v in self.items:
            if abs(u - x) < 880 and abs(v - y) < 680:
                if (u, v) in live:
                    self.taken.pop(k, None)
                elif k not in self.taken:
                    self.taken[k] = now
            r = dist[k]
            if r < 160:
                self.visited[k] = now
            available = (u, v) in live or (
                (abs(u - x) >= 880 or abs(v - y) >= 680) and now - self.taken.get(k, -200) >= 150
            )
            if available and kind == "health" and me["health"] < 10:
                s = w[0] + w[1] * (10 - me["health"]) / 10
            elif available and kind == "armor" and me["armor"] < 10:
                s = w[2]
            elif available and kind in WEAPONS and WEAPONS[kind] not in weps:
                s = w[3] if kind != "grenade" else w[4]
            elif r > 500:
                # Distant item locations also serve as destinations for exploration.
                s = w[14]
            else:
                continue
            s += (
                w[5] * math.log1p(r / 150)
                + w[6] * max(0, 1 - (now - self.visited.get(k, -100)) / 100)
                + w[7] * (k == self.goal)
                + w[8] * min(1, self.age / 30) * (k == self.goal)
            )
            if s > best:
                best, target, key = s, k, k

        for i, stats in enumerate(view["scores"]):
            if stats["deaths"] != self.deaths.get(i):
                self.memory.pop(i, None)
                self.deaths[i] = stats["deaths"]
        for enemy in view["others"]:
            self.memory[enemy["id"]] = (enemy, now)
        for i, (e, t) in self.memory.items():
            lag = now - t
            if lag > 70:
                continue
            r = math.hypot(e["x"] - x, e["y"] - y)
            if lag and r < 600:
                continue
            clear = not lag and e["clear"]
            if not clear and (there := m.index.get(cell(e))) is not None:
                r = float((m.visible[here] + m.cost[there]).min())
            s = (
                w[9]
                + w[10] * clear
                + w[11] * rich
                + w[12] * bool(lag)
                + w[13] * (r < 200)
                + w[5] * math.log1p(r / 150)
                + w[7] * (-1 - i == self.goal)
            )
            if s > best:
                best, target, key = s, e if not lag else dict(e, clear=False), -1 - i
        self.age = self.age + 1 if key == self.goal else 0
        self.goal = key
        return target if target is not None else self.items[0][0]

    def combat_action(self, me, others, hook, ax, ay):
        """Rank shots against the zero-valued option of continuing to navigate."""
        w = self.combat
        best = 0
        weapon = 0
        for e in others:
            if not e["clear"]:
                continue
            x, y = e["x"] - me["x"], e["y"] - me["y"]
            d = math.hypot(x, y)
            for gun in me["weapons"]:
                if gun in self.empty or (gun == 2 and me["weapon"] == 2 and me["ammo"] == 0):
                    continue
                # Share a weight on damage potential across weapons. The
                # features include reach, pellet spread and splash distance.
                if gun == 1:
                    if d > 64:
                        continue
                    score = w[0] * 2
                elif gun == 2:
                    score = w[0] + w[1] + w[2] * min(1, d / 500)
                elif gun == 3:
                    if d > 550:
                        continue
                    score = w[0] * min(3.0, 0.5 + 240 / (d + 1)) + w[3]
                elif gun == 4:
                    score = (
                        w[0] * (1.5 - abs(175 - d) / 180)
                        + w[4]
                        + w[5] * max(0, 1 - d / 160)
                        + w[6] * min(1, d / 500)
                    )
                else:
                    if d > 800:
                        continue
                    score = w[0] * 3
                score += w[7] * max(0, 1 - d / 400)
                if score > best:
                    best, weapon = score, gun
                    target = e
                    dx, dy, r = x, y, d
        if weapon:
            # Lead, gravitational acceleration and projectile drop all have
            # trainable coefficients. Aim is shared by firing and hooking.
            t = max(0, r - 21) / (1e6, 1e6, 44, 55, 20, 1e6)[weapon]
            lead = t * w[8]
            ax = dx + target["vx"] * lead
            ay = dy + target["vy"] * lead + w[9] * t * t * 0.25 * (not target["grounded"])
            ay -= w[10] * (0, 0, 0.000125, 0.000125, 0.0007, 0)[weapon] * r * r
            hook = w[11] + w[12] * (r / 380) > 0 and (not self.hooking or me["hooked"] >= 0)
        return hook, ax, ay, weapon

    def tick(self, view):
        me = view["me"]
        if not me:
            self.jumping = self.hooking = False
            self.goal = None
            self.empty.clear()
            return
        if me["ammo"] > 0:
            self.empty.discard(me["weapon"])
        elif me["ammo"] == 0 and me["weapon"] > 2:
            self.empty.add(me["weapon"])
        tile = cell(me)
        here = self.arena.index.get(tile, 0)
        goal = self.destination(view, me, here)
        way = self.navigate(me, goal, here)
        move, jump, hook, ax, ay = self.motion(me, way, tile)
        hook, ax, ay, weapon = self.combat_action(me, view["others"], hook, ax, ay)
        self.jumping, self.hooking = jump, hook
        norm = 1000 / max(1, math.hypot(ax, ay))
        return {
            "move": move,
            "jump": bool(jump),
            "hook": bool(hook),
            "aim_x": ax * norm,
            "aim_y": ay * norm,
            "fire": bool(weapon),
            "weapon": weapon,
        }


def route_episode(env, params, seed, turns):
    """Intrinsic reward for progress to a sequence of random waypoints."""
    view = env.reset(["dummy"], seed=seed, turns=turns)
    bot = Bot(env.info, params)
    m = bot.arena
    rng = np.random.default_rng(seed)
    goal = None
    reward = reached = 0
    while True:
        me = view["me"]
        action = None
        if me:
            tile = cell(me)
            here = m.index.get(tile, 0)
            if goal is None:
                goal = bot.items[rng.integers(len(bot.items))][0]
            before = m.dist[here][goal]
            way = bot.navigate(me, goal, here)
            move, jump, hook, ax, ay = bot.motion(me, way, tile)
            bot.jumping, bot.hooking = jump, hook
            norm = 1000 / max(1, math.hypot(ax, ay))
            action = {
                "move": move,
                "jump": bool(jump),
                "hook": hook,
                "aim_x": ax * norm,
                "aim_y": ay * norm,
            }
        view, done, _ = env.step(action)
        if me and view["me"]:
            new = view["me"]
            dist = m.dist[m.index.get(cell(new), 0)][goal]
            reward += max(-150, min(150, before - dist))
            x, y = m.xy[goal]
            if math.hypot(x - new["x"], y - new["y"]) < 44:
                goal = None
                reward += 350
                reached += 1
        if done:
            return reward / turns, reached


def battle(env, params, seed, turns, rivals):
    view = env.reset(rivals, seed=seed, turns=turns)
    bot = Bot(env.info, params)
    reward = 0
    while True:
        me = view["me"]
        view, done, points = env.step(bot.tick(view))
        new = view["me"]
        reward += view["hits"] * 0.085
        if me:
            hp = new["health"] + new["armor"] if new else 0
            change = hp - me["health"] - me["armor"]
            reward += (0.28 if change > 0 else 0.065) * change
            if new:
                reward += 0.35 * (len(new["weapons"]) - len(me["weapons"]))
        if done:
            own, *rest = view["scores"]
            reward += own["score"] - 0.7 * max(o["score"] for o in rest)
            reward += 0.8 * (points - 0.5)
            return reward, points


def train(env, params):
    rng = np.random.default_rng(236)
    candidates = []

    def evolve(module, generations, rivals, turns, sigma, collect=False):
        """Antithetic evolution strategy with momentum and RMS normalization."""
        mean = params[module].copy()
        velocity = np.zeros_like(mean)
        returns, scores = [], []
        for gen in range(1, generations + 1):
            scale = sigma * (1 - 0.55 * (gen - 1) / generations)
            noises = rng.standard_normal((12, mean.size))
            gains = []
            for noise in noises:
                # Use the same map, spawns and opponents for both perturbations.
                seed = int(rng.integers(1 << 30))
                opp = rivals[rng.integers(len(rivals))]
                pair = []
                for direction in (1, -1):
                    p = dict(params)
                    p[module] = mean + direction * scale * noise
                    if module == "motor":
                        reward, score = route_episode(env, p, seed, turns)
                    else:
                        reward, score = battle(env, p, seed, turns, opp)
                    pair.append(reward)
                    returns.append(reward)
                    scores.append(score)
                gains.append(pair[0] - pair[1])
            gains = np.asarray(gains)
            gains /= max(1e-6, np.sqrt(np.mean(gains * gains)))
            gradient = gains @ noises / len(gains)
            velocity = 0.55 * velocity + gradient
            mean += scale * 0.55 * velocity
            params[module] = mean.copy()
            env.save(params)
            if gen % 10 == 0 or gen == generations:
                env.log(
                    f"{module} gen {gen}, {env.ticks_left} left, "
                    f"reward {np.mean(returns[-240:]):.2f}, score {np.mean(scores[-240:]):.2f}"
                )
                if collect:
                    candidates.append(dict(params))
        env.log(f"{module} {mean.round(2)}")

    # Learn to get around, then to shoot in crowded games. Alternate improving
    # the destination preferences and the combat policy under those preferences.
    hunters = [["hunter"], ["fighter", "hunter"], ["hunter", "hunter"], ["fighter"]]
    opponents = [["hunter"], ["fighter"], ["fighter"], ["fighter", "hunter"], ["dummy"]]
    evolve("motor", 72, [None], 70, 1.0)
    evolve("combat", 40, hunters, 120, 0.6)
    evolve("goals", 55, opponents, 150, 0.8, True)
    evolve("combat", 20, opponents, 165, 0.4, True)
    evolve("goals", 20, opponents, 190, 0.48, True)

    # Successive halving on fresh common scenarios. Give the closer decisions
    # more turns and use the actual points to choose between checkpoints.
    rounds = [["fighter"], ["hunter"], ["fighter"], ["dummy"], ["fighter", "hunter"]]
    for stage, (trials, duration) in enumerate([(15, 240), (25, 360), (35, 600)]):
        totals = np.zeros(len(candidates))
        for j in range(trials):
            seed = int(rng.integers(1 << 30))
            for i, candidate in enumerate(candidates):
                reward, points = battle(env, candidate, seed, duration, rounds[j % len(rounds)])
                totals[i] += points + 0.15 * math.tanh(reward * 75 / duration)
            if j % 5 == 4:
                env.save(candidates[int(totals.argmax())])
        order = np.argsort(-totals)
        candidates = [candidates[i] for i in order[: (5, 2, 1)[stage]]]
        env.log(f"validation {stage + 1}, utilities {(totals / trials).round(3)}, kept {order[0]}")
    return candidates[0]
