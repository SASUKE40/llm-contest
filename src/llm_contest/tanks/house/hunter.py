import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Bot:
    """Drives at the nearest enemy, steering round walls, and fires where it stands."""

    def __init__(self, info):
        self.walls = info["walls"]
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

    def steer(self, me, x, y):
        want = math.atan2(y - me["y"], x - me["x"])
        for turn in (0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.7, -1.7, 2.3, -2.3):
            a = want + turn
            if all(
                self.open(me["x"] + d * math.cos(a), me["y"] + d * math.sin(a)) for d in (25, 55)
            ):
                want = a
                break
        off = wrap(want - me["heading"])
        return {"turn": off, "drive": 1 if abs(off) < 0.8 else 0.2}

    def tick(self, view):
        me = view["me"]
        gun = {"turn_gun": wrap(me["heading"] - me["gun"])}
        if view["enemies"]:
            foe = min(
                view["enemies"], key=lambda e: math.hypot(e["x"] - me["x"], e["y"] - me["y"])
            )
            self.goal = (foe["x"], foe["y"])
            off = wrap(math.atan2(foe["y"] - me["y"], foe["x"] - me["x"]) - me["gun"])
            gun = {"turn_gun": off, "fire": 2 if abs(off) < 0.06 else 0}
        elif math.hypot(self.goal[0] - me["x"], self.goal[1] - me["y"]) < 60:
            self.goal = (1000 - self.goal[0], 700 - self.goal[1])
        if math.hypot(500 - me["x"], 350 - me["y"]) > view["zone"]["r"] - 40:
            self.goal = (500, 350)
        return self.steer(me, *self.goal) | gun
