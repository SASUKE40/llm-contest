import math
import random

from .moves import Moves, aim_at, nearest


class Bot(Moves):
    """Runs at the nearest tee, shoots with the gun and hits it with the hammer."""

    def __init__(self, info):
        super().__init__(info)
        self.goal = None
        self.places = [(p["x"], p["y"]) for p in info["pickups"]]

    def tick(self, view):
        me = view["me"]
        if not me:
            self.goal = None
            return None
        foe = nearest(me, view["others"])
        if foe:
            self.goal = (foe["x"], foe["y"])
        elif self.goal is None or math.dist(self.goal, (me["x"], me["y"])) < 60:
            self.goal = random.choice(self.places)
        order = self.go(me, *self.goal)
        if foe and foe["clear"] and "aim_x" not in order:
            weapon = 1 if math.hypot(foe["x"] - me["x"], foe["y"] - me["y"]) < 60 else 2
            dx, dy = aim_at(me, foe, 0)
            order |= {"aim_x": dx, "aim_y": dy, "fire": 1, "weapon": weapon}
        return order
