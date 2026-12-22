import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Bot:
    """Keeps moving sideways to its target and aims where the target will be."""

    def __init__(self, info):
        self.walls = info["walls"]
        self.side = 1
        self.stuck = 0
        self.goal = (500, 350)

    def open(self, x, y):
        return (
            25 < x < 975
            and 25 < y < 675
            and all(
                math.hypot(
                    max(w["x"] - x, 0, x - w["x"] - w["w"]),
                    max(w["y"] - y, 0, y - w["y"] - w["h"]),
                )
                > 25
                for w in self.walls
            )
        )

    def steer(self, me, want):
        for turn in (0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.7, -1.7, 2.3, -2.3):
            a = want + turn
            if all(
                self.open(me["x"] + d * math.cos(a), me["y"] + d * math.sin(a)) for d in (25, 60)
            ):
                want = a
                break
        off = wrap(want - me["heading"])
        if abs(off) > math.pi / 2:  # quicker to reverse
            return {"turn": wrap(off + math.pi), "drive": -1}
        return {"turn": off, "drive": 1}

    def lead(self, me, foe, speed):
        x, y = foe["x"], foe["y"]
        vx = foe["speed"] * math.cos(foe["heading"])
        vy = foe["speed"] * math.sin(foe["heading"])
        for _ in range(6):
            t = math.hypot(x - me["x"], y - me["y"]) / speed
            nx, ny = foe["x"] + vx * t, foe["y"] + vy * t
            if not self.open(nx, ny):
                break
            x, y = nx, ny
        return math.atan2(y - me["y"], x - me["x"])

    def tick(self, view):
        me = view["me"]
        out = {"turn_gun": wrap(me["heading"] - me["gun"])}
        foe = None
        if view["enemies"]:
            foe = min(
                view["enemies"], key=lambda e: math.hypot(e["x"] - me["x"], e["y"] - me["y"])
            )
            self.goal = (foe["x"], foe["y"])
            distance = math.hypot(foe["x"] - me["x"], foe["y"] - me["y"])
            power = 3 if distance < 200 else 2 if distance < 400 else 1
            off = wrap(self.lead(me, foe, 18 - 3 * power) - me["gun"])
            out = {"turn_gun": off}
            if abs(off) < 15 / max(distance, 40) and me["energy"] > 8:
                out["fire"] = power

        if any(e["type"] in ("hit_by", "blocked") for e in view["events"]):
            self.stuck += 1
            if self.stuck > 6:
                self.side, self.stuck = -self.side, 0
        if math.hypot(500 - me["x"], 350 - me["y"]) > view["zone"]["r"] - 60:
            want = math.atan2(350 - me["y"], 500 - me["x"])
        elif foe:
            bearing = math.atan2(foe["y"] - me["y"], foe["x"] - me["x"])
            want = bearing + self.side * (1.2 if distance > 300 else 1.9)
        else:
            if math.hypot(self.goal[0] - me["x"], self.goal[1] - me["y"]) < 60:
                self.goal = (1000 - self.goal[0], 700 - self.goal[1])
            want = math.atan2(self.goal[1] - me["y"], self.goal[0] - me["x"])
        return self.steer(me, want) | out
