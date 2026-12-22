import math
import random

from .moves import Moves, aim_at, nearest


class Bot(Moves):
    """Collects weapons and health, keeps its distance, and aims where the target will be."""

    def __init__(self, info):
        super().__init__(info)
        self.places = info["pickups"]
        self.goal, self.until, self.side = None, 0, 1

    def wanted(self, me):
        """The kinds of pickup worth a walk."""
        kinds = {
            k for k, w in (("shotgun", 3), ("grenade", 4), ("laser", 5)) if w not in me["weapons"]
        }
        if me["health"] < 8:
            kinds.add("health")
        if me["armor"] < 4:
            kinds.add("armor")
        return kinds

    def choose(self, me, distance):
        have = me["weapons"]
        if distance < 55:
            return 1
        if 3 in have and distance < 260:
            return 3
        if 4 in have and 140 < distance < 600:
            return 4
        if 5 in have and distance < 700:
            return 5
        return 2

    def tick(self, view):
        me = view["me"]
        if not me:
            self.goal = None
            return None
        foe = nearest(me, view["others"])
        distance = math.hypot(foe["x"] - me["x"], foe["y"] - me["y"]) if foe else 9999
        kinds = self.wanted(me)
        loot = nearest(me, [p for p in view["pickups"] if p["kind"] in kinds])
        near = loot and math.hypot(loot["x"] - me["x"], loot["y"] - me["y"])
        weak = me["health"] + me["armor"] < 6

        if loot and (near < 250 or weak or not foe):
            order = self.go(me, loot["x"], loot["y"])
        elif foe and foe["clear"] and 90 < distance < 320 and me["weapon"] != 1:
            if random.random() < 0.08:
                self.side = -self.side
            hop = random.random() < 0.15 and not self.jumped
            self.jumped = hop
            order = {"move": self.side, "jump": hop}
        elif foe:
            order = self.go(me, foe["x"], foe["y"])
        else:
            if self.goal is None or view["turn"] > self.until:
                goals = [p for p in self.places if p["kind"] in kinds] or self.places
                self.goal, self.until = random.choice(goals), view["turn"] + 60
            if math.hypot(self.goal["x"] - me["x"], self.goal["y"] - me["y"]) < 40:
                self.until = 0
            order = self.go(me, self.goal["x"], self.goal["y"])

        if foe and foe["clear"] and "aim_x" not in order:
            weapon = self.choose(me, distance)
            dx, dy = aim_at(me, foe, weapon)
            order |= {"aim_x": dx, "aim_y": dy, "fire": 1, "weapon": weapon}
        return order
