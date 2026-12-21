import math


class Bot:
    """Stays put, aims straight at the nearest enemy and fires."""

    def __init__(self, info):
        pass

    def tick(self, view):
        me = view["me"]
        if not view["enemies"]:
            return {"turn_gun": 0.05}
        foe = min(view["enemies"], key=lambda e: math.hypot(e["x"] - me["x"], e["y"] - me["y"]))
        aim = math.atan2(foe["y"] - me["y"], foe["x"] - me["x"])
        off = (aim - me["gun"] + math.pi) % (2 * math.pi) - math.pi
        return {"turn_gun": off, "fire": 2 if abs(off) < 0.05 else 0}
