import math
import random
from collections import deque

FIELDS = {}  # walking distances to a tile, by map and tile


class Moves:
    """Finds the way through a Teeworlds map and looks after the buttons."""

    def __init__(self, info):
        self.id, self.tile = info["id"], info["tile"]
        self.map_name, self.rows = info["map_name"], info["map"]
        self.jumped = self.hooking = False
        self.still, self.last, self.shake, self.reach = 0, (0, 0), 0, 0

    def tile_at(self, x, y):
        return int(x // self.tile), int(y // self.tile)

    def open(self, tx, ty):
        return self.rows[ty][tx] == " "

    def field(self, goal):
        """The number of steps to the goal from every tile that leads there."""
        key = (self.map_name, goal)
        if key not in FIELDS:
            if len(FIELDS) > 3000:
                FIELDS.clear()
            steps, queue = {goal: 0}, deque([goal])
            while queue:
                x, y = here = queue.popleft()
                for near in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if near not in steps and self.open(*near):
                        steps[near] = steps[here] + 1
                        queue.append(near)
            FIELDS[key] = steps
        return FIELDS[key]

    def free_line(self, x, y, to_x, to_y):
        n = int(math.hypot(to_x - x, to_y - y) // 12) + 1
        return all(
            self.open(*self.tile_at(x + (to_x - x) * i / n, y + (to_y - y) * i / n))
            for i in range(n + 1)
        )

    def onward(self, tile, steps):
        """The next tile on the shortest way."""
        x, y = tile
        near = ((x, y - 1), (x + 1, y), (x - 1, y), (x, y + 1))
        return min(near, key=lambda t: steps.get(t, 1 << 20))

    def climbs(self, tile, steps):
        """Whether the way soon goes up by more than a jump."""
        height = tile[1] - 3
        for _ in range(14):
            if not steps[tile]:
                return False
            tile = self.onward(tile, steps)
            if tile[1] <= height:
                return True
        return False

    def next_point(self, me, goal):
        """The furthest point on the way to the goal that can be reached in a straight line."""
        steps, here = self.field(goal), self.tile_at(me["x"], me["y"])
        if here not in steps:
            return None
        best = here
        for _ in range(9):
            if here == goal:
                break
            here = self.onward(here, steps)
            if not self.free_line(me["x"], me["y"], (here[0] + 0.5) * 32, (here[1] + 0.5) * 32):
                break
            best = here
        return (best[0] + 0.5) * self.tile, (best[1] + 0.5) * self.tile

    def anchor(self, me, steps):
        """The direction in which the hook finds the hold that is furthest along the way."""
        best, gain = None, steps[self.tile_at(me["x"], me["y"])] - 3
        for i in range(17):
            a = -math.pi * i / 16
            cos, sin, before = math.cos(a), math.sin(a), None
            for d in range(24, 370, 14):
                here = self.tile_at(me["x"] + d * cos, me["y"] + d * sin)
                if not (0 <= here[1] < len(self.rows) and 0 <= here[0] < len(self.rows[0])):
                    break
                if not self.open(*here):
                    left = steps.get(before, 1 << 20)
                    if self.rows[here[1]][here[0]] == "#" and d > 90 and left < gain:
                        best, gain = (a, left), left
                    break
                before = here
        return best

    def go(self, me, x, y):
        """Buttons that lead towards a place. May claim the aim, to throw the hook."""
        here = (me["x"], me["y"])
        self.still = self.still + 1 if math.dist(here, self.last) < 4 else 0
        self.last = here
        if self.still > 8:
            self.shake, self.still = 6, 0
        if self.shake:  # stuck: wriggle
            self.shake -= 1
            self.jumped, self.hooking = not self.jumped, False
            return {"move": random.choice((-1, 1)), "jump": self.jumped}
        goal, tile = self.tile_at(x, y), self.tile_at(*here)
        steps, point = self.field(goal), self.next_point(me, goal) or (x, y)
        dx, dy = point[0] - me["x"], point[1] - me["y"]
        order = {"move": (dx > 6) - (dx < -6)}
        ahead = me["x"] + 24 * order["move"]
        blocked = order["move"] and not self.open(*self.tile_at(ahead, me["y"]))
        up = dy < -24 or blocked
        self.jumped = bool(
            up and not self.jumped and (me["grounded"] or (me["air_jump"] and me["vy"] > -2))
        )
        order["jump"] = self.jumped
        if self.hooking:
            gripped = me["hook"] and math.dist(here, (me["hook_x"], me["hook_y"])) > 50
            self.hooking = bool(gripped and steps.get(tile, 0) > self.reach)
        elif tile in steps and self.climbs(tile, steps):
            found = self.anchor(me, steps)
            if found:
                self.hooking, self.reach = True, found[1]
                order["aim_x"], order["aim_y"] = math.cos(found[0]), math.sin(found[0])
        order["hook"] = self.hooking
        return order


SPEED = {2: 44.0, 3: 55.0, 4: 20.0}  # of the shots, in units per game tick


def aim_at(me, foe, weapon):
    """Where to aim so that the shot meets a target that keeps its speed."""
    dx, dy = foe["x"] - me["x"], foe["y"] - me["y"]
    if weapon in SPEED:
        t = math.hypot(dx, dy) / SPEED[weapon]
        fall = 0 if foe["grounded"] else 0.25 * t * t
        dx, dy = dx + foe["vx"] * t, dy + foe["vy"] * t + fall
        if weapon == 4:  # a grenade falls 7 / 10000 of its distance squared
            dy -= 7 * (t * SPEED[4]) ** 2 / 10000
    return dx, dy


def nearest(me, things):
    return min(things, key=lambda o: math.hypot(o["x"] - me["x"], o["y"] - me["y"]), default=None)
