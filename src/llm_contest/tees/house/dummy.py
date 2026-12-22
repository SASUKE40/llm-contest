from .moves import nearest


class Bot:
    """Stands where it appears and shoots straight at whoever it can see."""

    def __init__(self, info):
        pass

    def tick(self, view):
        me = view["me"]
        foe = me and nearest(me, [t for t in view["others"] if t["clear"]])
        if not foe:
            return None
        return {"aim_x": foe["x"] - me["x"], "aim_y": foe["y"] - me["y"], "fire": 1, "weapon": 2}
