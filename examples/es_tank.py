"""A small example learner: evolution strategies on a linear policy.

uv run llm-contest tanks --rl --allow-code --no-models --bot examples/es_tank.py
"""

import math

import numpy as np

FEATURES, OUTPUTS = 14, 4


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def init_params():
    return np.zeros((OUTPUTS, FEATURES))


class Bot:
    def __init__(self, info, params):
        self.w = params
        self.last = None

    def features(self, view):
        me = view["me"]
        f = np.zeros(FEATURES)
        f[0] = 1.0
        f[1] = me["speed"] / 6
        f[2] = 1.0 if me["reload"] <= 1 else 0.0
        if view["enemies"]:
            foe = min(
                view["enemies"], key=lambda e: math.hypot(e["x"] - me["x"], e["y"] - me["y"])
            )
            self.last = (foe["x"], foe["y"])
            dx, dy = foe["x"] - me["x"], foe["y"] - me["y"]
            distance = math.hypot(dx, dy)
            bearing = math.atan2(dy, dx)
            aim = wrap(bearing - me["gun"])
            # How far the target will move across the line of fire, as an angle.
            across = foe["speed"] * math.sin(foe["heading"] - bearing) / 12
            f[3] = 1.0
            f[4] = max(-1.0, min(1.0, aim / 0.12))
            f[5] = across * 5
            f[6] = math.exp(-((aim * distance / 25) ** 2))
            f[7] = distance / 500
            f[8] = math.sin(bearing - me["heading"])
            f[9] = math.cos(bearing - me["heading"])
        elif self.last:
            bearing = math.atan2(self.last[1] - me["y"], self.last[0] - me["x"])
            f[10] = wrap(bearing - me["gun"])
            f[11] = math.sin(bearing - me["heading"])
        zone = view["zone"]
        home = math.atan2(zone["y"] - me["y"], zone["x"] - me["x"])
        edge = math.hypot(zone["x"] - me["x"], zone["y"] - me["y"]) / max(zone["r"], 1.0)
        f[12] = math.sin(home - me["heading"]) * min(edge, 2.0)
        f[13] = min(edge, 2.0)
        return f

    def tick(self, view):
        drive, turn, gun, fire = np.tanh(self.w @ self.features(view))
        return {
            "drive": drive,
            "turn": turn * 0.08,
            "turn_gun": gun * 0.12,
            "fire": 1 + 2 * fire if fire > 0 else 0,
        }


def episode(env, params, rival, seed):
    view = env.reset([rival], seed=seed)
    bot = Bot(env.info, params)
    dealt = taken = 0.0
    done = False
    while not done:
        view, done, points = env.step(bot.tick(view))
        for e in view["events"]:
            if e["type"] == "hit":
                dealt += e["damage"]
            elif e["type"] == "hit_by":
                taken += e["damage"]
    return points + 0.01 * dealt - 0.004 * taken, points


def train(env, params):
    rng = np.random.default_rng(0)
    pairs, sigma, rate = 12, 0.25, 0.25
    generation, wins = 0, []
    while True:
        # Start with the easiest rival and add the harder ones as training goes on.
        rivals = ["turret", "hunter", "sniper"][: 1 + min(2, generation // 12)]
        rival, seed = rivals[generation % len(rivals)], int(rng.integers(1 << 30))
        noise = rng.standard_normal((pairs, *params.shape))
        gain = np.zeros(pairs)
        for i, n in enumerate(noise):
            up, a = episode(env, params + sigma * n, rival, seed + i % 3)
            down, b = episode(env, params - sigma * n, rival, seed + i % 3)
            gain[i] = up - down
            wins += [a, b]
        params = params + rate * np.tensordot(gain, noise, 1) / (pairs * (gain.std() + 1e-6))
        generation += 1
        env.save(params)
        if generation % 5 == 0:
            env.log(f"generation {generation}, {env.ticks_left} ticks left, "
                    f"points {np.mean(wins[-120:]):.2f}, last rival {rival}")
