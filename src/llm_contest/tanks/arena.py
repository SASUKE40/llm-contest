"""The battlefield: map, physics and rules. Nothing here trusts a bot.

x grows to the right and y grows downwards. Angles are radians, as returned by math.atan2(dy, dx).
"""

import math
import random
from dataclasses import dataclass, field

WIDTH, HEIGHT = 1000, 700
RADIUS = 20
MAX_SPEED = 6.0
ACCELERATION = 0.5
BODY_TURN = 0.08
GUN_TURN = 0.12
ENERGY = 100.0
MIN_POWER, MAX_POWER = 1.0, 3.0
ZONE_START, ZONE_END = 700, 1500  # ticks between which the safe circle shrinks to nothing
ZONE_RADIUS = math.hypot(WIDTH, HEIGHT) / 2
ZONE_DAMAGE = 0.4
MAX_TICKS = 2000
GAP = 3 * RADIUS  # narrowest passage between walls
MAX_TANKS = 8


def shell_speed(power: float) -> float:
    return 18 - 3 * power


def shell_damage(power: float) -> float:
    return 6 * power - 1


def reload_ticks(power: float) -> int:
    return round(8 + 6 * power)


def zone_radius(tick: int) -> float:
    left = (ZONE_END - tick) / (ZONE_END - ZONE_START)
    return ZONE_RADIUS * min(1.0, max(0.0, left))


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class Wall:
    x: float  # top left corner
    y: float
    w: float
    h: float

    def distance(self, x: float, y: float) -> float:
        dx = max(self.x - x, 0, x - self.x - self.w)
        dy = max(self.y - y, 0, y - self.y - self.h)
        return math.hypot(dx, dy)

    def crossing(self, x0: float, y0: float, x1: float, y1: float) -> float | None:
        """How far along the segment (0 to 1) it first touches the wall, if it does."""
        enter, leave = 0.0, 1.0
        for start, delta, low, high in (
            (x0, x1 - x0, self.x, self.x + self.w),
            (y0, y1 - y0, self.y, self.y + self.h),
        ):
            if delta == 0:
                if not low <= start <= high:
                    return None
                continue
            a, b = sorted(((low - start) / delta, (high - start) / delta))
            enter, leave = max(enter, a), min(leave, b)
            if enter > leave:
                return None
        return enter

    def near(self, other: "Wall", gap: float) -> bool:
        return (
            self.x < other.x + other.w + gap
            and other.x < self.x + self.w + gap
            and self.y < other.y + other.h + gap
            and other.y < self.y + self.h + gap
        )


@dataclass
class Tank:
    id: int
    x: float
    y: float
    heading: float
    gun: float
    speed: float = 0.0
    energy: float = ENERGY
    reload: int = 0
    died: int | None = None  # tick
    cause: str = ""
    shots: int = 0
    hits: int = 0
    dealt: float = 0.0
    events: list[dict] = field(default_factory=list)

    @property
    def alive(self) -> bool:
        return self.died is None


@dataclass
class Shell:
    owner: int
    x: float
    y: float
    heading: float
    power: float


@dataclass(frozen=True)
class Command:
    drive: float = 0.0
    turn: float = 0.0
    turn_gun: float = 0.0
    fire: float = 0.0

    @classmethod
    def parse(cls, raw: object) -> "Command":
        """Raise ValueError unless `raw` is a dict of known, finite numbers."""
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"tick() must return a dict or None, not {type(raw).__name__}")  # noqa: TRY004
        unknown = set(raw) - {"drive", "turn", "turn_gun", "fire"}
        if unknown:
            raise ValueError(f"tick() returned unknown keys: {sorted(unknown)}")
        for key, value in raw.items():
            if not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"tick() returned {key}={value!r}, which is not a finite number")
        return cls(**{k: float(v) for k, v in raw.items()})


def starts(count: int, seed: str) -> list[tuple[float, float]]:
    """Evenly spread around the centre, so opponents in a duel start point-symmetric."""
    offset = random.Random(f"starts-{seed}").uniform(0, 2 * math.pi)
    angles = [offset + 2 * math.pi * i / count for i in range(count)]
    return [
        (WIDTH / 2 + 0.41 * WIDTH * math.cos(a), HEIGHT / 2 + 0.38 * HEIGHT * math.sin(a))
        for a in angles
    ]


def make_walls(count: int, seed: str) -> list[Wall]:
    """Random blocks in point-symmetric pairs, always leaving room to drive between them."""
    rng = random.Random(f"walls-{seed}")
    spots, walls = starts(count, seed), []
    for _ in range(300):
        w, h = rng.uniform(40, 200), rng.uniform(40, 200)
        x, y = rng.uniform(GAP, WIDTH - GAP - w), rng.uniform(GAP, HEIGHT - GAP - h)
        pair = [Wall(x, y, w, h), Wall(WIDTH - x - w, HEIGHT - y - h, w, h)]
        blocked = pair[0].near(pair[1], GAP) or any(
            new.near(old, GAP) for new in pair for old in walls
        )
        if blocked or any(p.distance(*spot) < GAP for p in pair for spot in spots):
            continue
        walls += pair
        if len(walls) == 8:
            break
    return walls


class Arena:
    def __init__(self, count: int, seed: str):
        if not 2 <= count <= MAX_TANKS:
            raise ValueError(f"an arena holds 2 to {MAX_TANKS} tanks")
        self.tick = 0
        self.walls = make_walls(count, seed)
        self.shells: list[Shell] = []
        self.tanks = []
        for i, (x, y) in enumerate(starts(count, seed)):
            inward = math.atan2(HEIGHT / 2 - y, WIDTH / 2 - x)
            self.tanks.append(Tank(i, x, y, inward, inward))

    @property
    def over(self) -> bool:
        return sum(t.alive for t in self.tanks) < 2 or self.tick >= MAX_TICKS

    def info(self, tank: Tank) -> dict:
        return {
            "id": tank.id,
            "tanks": len(self.tanks),
            "walls": [{"x": w.x, "y": w.y, "w": w.w, "h": w.h} for w in self.walls],
        }

    def sees(self, tank: Tank, x: float, y: float) -> bool:
        return all(w.crossing(tank.x, tank.y, x, y) is None for w in self.walls)

    def view(self, tank: Tank) -> dict:
        """What one tank knows this tick. Hands over its events, so call it once per tick."""
        events, tank.events = tank.events, []
        return {
            "tick": self.tick,
            "me": {
                "x": tank.x,
                "y": tank.y,
                "heading": tank.heading,
                "gun": tank.gun,
                "speed": tank.speed,
                "energy": tank.energy,
                "reload": tank.reload,
            },
            "enemies": [
                {
                    "id": t.id,
                    "x": t.x,
                    "y": t.y,
                    "heading": t.heading,
                    "gun": t.gun,
                    "speed": t.speed,
                    "energy": t.energy,
                }
                for t in self.tanks
                if t.alive and t is not tank and self.sees(tank, t.x, t.y)
            ],
            "shells": [
                {
                    "x": s.x,
                    "y": s.y,
                    "heading": s.heading,
                    "speed": shell_speed(s.power),
                    "power": s.power,
                }
                for s in self.shells
                if s.owner != tank.id and self.sees(tank, s.x, s.y)
            ],
            "alive": sum(t.alive for t in self.tanks),
            "zone": {"x": WIDTH / 2, "y": HEIGHT / 2, "r": zone_radius(self.tick)},
            "events": events,
        }

    def kill(self, tank: Tank, cause: str) -> None:
        tank.died, tank.cause = self.tick, cause
        for other in self.tanks:
            if other.alive:
                other.events.append({"type": "death", "id": tank.id})

    def step(self, commands: dict[int, Command]) -> None:
        """Advance one tick. Living tanks without a command coast to a stop."""
        self.tick += 1
        living = [t for t in self.tanks if t.alive]
        orders = {t.id: commands.get(t.id, Command()) for t in living}
        for t in living:
            self._drive(t, orders[t.id])
        self._move_shells()
        for t in living:
            self._fire(t, orders[t.id])
        r = zone_radius(self.tick)
        for t in living:
            if math.hypot(t.x - WIDTH / 2, t.y - HEIGHT / 2) > r:
                t.energy -= ZONE_DAMAGE
                if t.energy <= 0 and not t.cause:
                    t.cause = "zone"
        dead = [t for t in living if t.energy <= 0]
        for t in dead:
            self.kill(t, t.cause)

    def _drive(self, t: Tank, order: Command) -> None:
        t.heading = wrap(t.heading + clamp(order.turn, BODY_TURN))
        t.gun = wrap(t.gun + clamp(order.turn_gun, GUN_TURN))
        target = clamp(order.drive, 1.0) * MAX_SPEED
        t.speed += clamp(target - t.speed, ACCELERATION)
        dx, dy = t.speed * math.cos(t.heading), t.speed * math.sin(t.heading)
        if self._free(t, t.x + dx, t.y + dy):
            t.x, t.y = t.x + dx, t.y + dy
            return
        # Blocked: slide along whatever is in the way, at half speed.
        t.speed /= 2
        if self._free(t, t.x + dx / 2, t.y):
            t.x += dx / 2
        elif self._free(t, t.x, t.y + dy / 2):
            t.y += dy / 2
        else:
            t.speed = 0.0
        t.events.append({"type": "blocked"})

    def _free(self, tank: Tank, x: float, y: float) -> bool:
        return (
            RADIUS <= x <= WIDTH - RADIUS
            and RADIUS <= y <= HEIGHT - RADIUS
            and all(w.distance(x, y) >= RADIUS for w in self.walls)
            and all(
                math.hypot(t.x - x, t.y - y) >= 2 * RADIUS
                for t in self.tanks
                if t.alive and t is not tank
            )
        )

    def _fire(self, t: Tank, order: Command) -> None:
        t.reload = max(0, t.reload - 1)
        if order.fire <= 0 or t.reload or t.energy <= 0:
            return
        power = max(MIN_POWER, min(MAX_POWER, order.fire))
        if t.energy <= power:
            return
        t.energy -= power
        t.reload = reload_ticks(power)
        t.shots += 1
        self.shells.append(Shell(t.id, t.x, t.y, t.gun, power))

    def _move_shells(self) -> None:
        flying = []
        for s in self.shells:
            speed = shell_speed(s.power)
            x1, y1 = s.x + speed * math.cos(s.heading), s.y + speed * math.sin(s.heading)
            stops = [c for w in self.walls if (c := w.crossing(s.x, s.y, x1, y1)) is not None]
            reach = min(stops, default=1.0)
            hits = [
                (c, t)
                for t in self.tanks
                if t.alive and t.id != s.owner
                if (c := _meets(s.x, s.y, x1, y1, t.x, t.y)) is not None and c <= reach
            ]
            if hits:
                self._hit(s, min(hits, key=lambda hit: hit[0])[1])
            elif not stops and 0 <= x1 <= WIDTH and 0 <= y1 <= HEIGHT:
                s.x, s.y = x1, y1
                flying.append(s)
        self.shells = flying

    def _hit(self, s: Shell, victim: Tank) -> None:
        damage, shooter = shell_damage(s.power), self.tanks[s.owner]
        victim.energy -= damage
        victim.events.append({"type": "hit_by", "id": s.owner, "damage": damage})
        if victim.energy <= 0 and not victim.cause:
            victim.cause = f"shell from tank {s.owner}"
        shooter.hits += 1
        shooter.dealt += damage
        if shooter.alive:
            shooter.energy += 2 * s.power
            shooter.events.append({"type": "hit", "id": victim.id, "damage": damage})


def _meets(x0: float, y0: float, x1: float, y1: float, cx: float, cy: float) -> float | None:
    """How far along the segment (0 to 1) it first comes within RADIUS of a point, if it does."""
    dx, dy, fx, fy = x1 - x0, y1 - y0, x0 - cx, y0 - cy
    c = fx * fx + fy * fy - RADIUS * RADIUS
    if c <= 0:
        return 0.0
    a, b = dx * dx + dy * dy, 2 * (fx * dx + fy * dy)
    root = b * b - 4 * a * c
    if root < 0:
        return None
    t = (-b - math.sqrt(root)) / (2 * a)
    return t if 0 <= t <= 1 else None
