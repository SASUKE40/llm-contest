"""A learner for Teeworlds: a policy gradient on a structured linear policy.

Every decision is a small choice whose scores are linear in a few features, and all of the weights
are learned:

* where to aim: one of a few candidate directions (lead the target, go straight at it, follow the
  path to it, throw the hook there, up, down);
* where to walk: left, stay or right;
* jump, hook, fire: yes or no;
* the weapon: the one with the best score.

The game looks the same in a mirror, so left and right only ever depend on features that flip sign
in a mirror, which halves what has to be learned.

While it trains, the policy samples; when it plays, it takes the best choice.

The map is prepared once per process: distance fields from every pickup and from every 64x64 block
of the map (a target is always near one of them), and a table that says which tile a hook thrown
from anywhere in each of 16 directions would grip.
"""

import math

import numpy as np

BIG = 1 << 13
BLOCK = 2  # tiles per block of possible target positions
SUB = 2  # positions per tile in the hook table
DIRS = 16
CLIMB = 1  # what going up one tile costs in the path fields

# speeds in units per tick (0 = hits at once) and how far a shot falls, per weapon
SPEED = (0.0, 0.0, 44.0, 55.0, 20.0, 0.0)
DROP = (0.0, 0.0, 0.000125, 0.000125, 0.0007, 0.0)
RELOAD = (0, 6, 6, 25, 25, 40)  # ticks between shots
COS = [math.cos(k * 2 * math.pi / DIRS) for k in range(DIRS)]
SIN = [math.sin(k * 2 * math.pi / DIRS) for k in range(DIRS)]
GROUPS = ("health", "armor", "weapon")

_MAPS = {}


def _bfs(sources, nbr, size, climb):
    """Cost of the cheapest way from the nearest source to every cell; BIG where there is none.

    Walking sideways or down costs 1, going up costs `climb`, because up needs a jump or the hook.
    """
    dist = [BIG] * size
    buckets = [[] for _ in range(climb + 1)]
    pending = 0
    for s in sources:
        if dist[s] == BIG:
            dist[s] = 0
            buckets[0].append(s)
            pending += 1
    d = 0
    while pending > 0:
        here = buckets[d % (climb + 1)]
        while here:
            c = here.pop()
            pending -= 1
            if dist[c] != d:
                continue
            for m, cost in nbr[c]:
                if d + cost < dist[m]:
                    dist[m] = d + cost
                    buckets[(d + cost) % (climb + 1)].append(m)
                    pending += 1
        d += 1
    return dist


def _directions(dist, height, width):
    """For a batch of distance fields, the way to walk from every cell: (batch, cells) int8."""
    d = dist.astype(np.float32).reshape(-1, height, width)
    pad = np.full((len(d), height + 2, width + 2), BIG, np.float32)
    pad[:, 1:-1, 1:-1] = d
    gx = np.zeros_like(d)
    gy = np.zeros_like(d)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if ox or oy:
                gain = np.maximum(d - pad[:, 1 + oy : 1 + oy + height, 1 + ox : 1 + ox + width], 0.0)
                gain /= math.hypot(ox, oy)
                gx += gain * ox
                gy += gain * oy
    norm = np.sqrt(gx * gx + gy * gy)
    norm[norm < 1e-6] = 1.0
    gx /= norm
    gy /= norm
    return (gx * 127).astype(np.int8).reshape(len(d), -1), (gy * 127).astype(np.int8).reshape(len(d), -1)


def _build(rows, pickups):
    height, width = len(rows), len(rows[0])
    size = height * width
    kind = [[0] * width for _ in range(height)]  # 0 air, 1 hookable, 2 unhookable, 3 deadly
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "#":
                kind[y][x] = 1
            elif ch == "=":
                kind[y][x] = 2
            elif ch == "x":
                kind[y][x] = 3
    free = [[not kind[y][x] for x in range(width)] for y in range(height)]
    nbr = [[] for _ in range(size)]
    for y in range(height):
        for x in range(width):
            if free[y][x]:
                c = y * width + x
                if y > 0 and free[y - 1][x]:
                    nbr[c].append((c - width, CLIMB))
                if y < height - 1 and free[y + 1][x]:
                    nbr[c].append((c + width, 1))
                if x > 0 and free[y][x - 1]:
                    nbr[c].append((c - 1, 1))
                if x < width - 1 and free[y][x + 1]:
                    nbr[c].append((c + 1, 1))

    # --- fields towards every pickup, so that the ones that are gone can be left out
    spots = [p for p in pickups if p["kind"] in GROUPS]
    fields = np.array(
        [_bfs([int(p["y"] // 32) * width + int(p["x"] // 32)], nbr, size, CLIMB) for p in spots], np.int16
    )
    fx, fy = _directions(fields, height, width)
    groups = [np.array([i for i, p in enumerate(spots) if p["kind"] == g], np.int64) for g in GROUPS]
    index = {(p["x"], p["y"]): i for i, p in enumerate(spots)}

    # --- fields towards every block of the map, for a target anywhere
    bw, bh = (width + BLOCK - 1) // BLOCK, (height + BLOCK - 1) // BLOCK
    block_of = np.full(bw * bh, -1, np.int64)
    sources = []
    for by in range(bh):
        for bx in range(bw):
            cells = [
                y * width + x
                for y in range(by * BLOCK, min(height, by * BLOCK + BLOCK))
                for x in range(bx * BLOCK, min(width, bx * BLOCK + BLOCK))
                if free[y][x]
            ]
            if cells:
                block_of[by * bw + bx] = len(sources)
                sources.append(cells)
    goals = np.array([_bfs(s, nbr, size, CLIMB) for s in sources], np.int16)
    gx, gy = _directions(goals, height, width)

    # --- where a hook thrown from a 16-unit position in each of 16 directions grips, and the free
    # cell just before it, which is where the tee ends up
    hh, ww = height * SUB, width * SUB
    uu, vv = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    uu = (uu + 0.5) / SUB  # the centre of the position, in tiles
    vv = (vv + 0.5) / SUB
    kinds = np.array(kind, np.int8)
    hook_cell = np.full((hh * ww, DIRS), -1, np.int32)
    hook_far = np.zeros((hh * ww, DIRS), np.float32)
    for k in range(DIRS):
        ca, sa = COS[k] / SUB, SIN[k] / SUB  # one step of 16 units, in tiles
        done = np.zeros((hh, ww), bool)
        ptx = np.floor(uu).astype(np.int64)
        pty = np.floor(vv).astype(np.int64)
        for s in range(1, 25):
            tx = np.floor(uu + s * ca).astype(np.int64)
            ty = np.floor(vv + s * sa).astype(np.int64)
            inside = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
            txc = np.clip(tx, 0, width - 1)
            tyc = np.clip(ty, 0, height - 1)
            solid = inside & (kinds[tyc, txc] != 0)
            fresh = solid & ~done
            if fresh.any():
                flat = fresh.reshape(-1)
                grip = kinds[tyc, txc][fresh] != 2
                hook_cell[flat, k] = np.where(grip, (pty * width + ptx)[fresh], -1)
                hook_far[flat, k] = 16.0 * s
            done |= solid
            ptx, pty = txc, tyc
    return {
        "width": width,
        "height": height,
        "bw": bw,
        "spots": spots,
        "index": index,
        "groups": groups,
        "fields": np.ascontiguousarray(fields.T),
        "fx": np.ascontiguousarray(fx.T),
        "fy": np.ascontiguousarray(fy.T),
        "block_of": block_of,
        "goals": goals,
        "gx": gx,
        "gy": gy,
        "hook_cell": hook_cell,
        "hook_far": hook_far,
    }


def _mapdata(info):
    data = _MAPS.get(info["map_name"])
    if data is None:
        data = _MAPS[info["map_name"]] = _build(info["map"], info["pickups"])
    return data


# ---------------------------------------------------------------- the policy

CTX = 3  # 1, clear, hook gain: what the scores of the aim candidates depend on
AIM = 5  # lead, straight, path, up, down
SGN = 10  # what flips in a mirror: decides left, stay or right
JUMPF = 7  # 1, grounded, air jump, falling, way up or down, near, danger
HOOKF = 7  # 1, gain, flying, attached, still pulling, danger, way up or down
FIREF = 6  # 1, clear, near, aim at the target, can fire, grenade
WPN = 4  # 1, near, far, clear; the bonus for keeping the weapon in hand is a weight of its own
_SHAPES = ((AIM, CTX), (SGN + 1,), (JUMPF,), (HOOKF,), (FIREF,), (5 * WPN + 1,))
_OFF = [0]
for _n in (AIM * CTX, SGN + 1, JUMPF, HOOKF, FIREF, 5 * WPN + 1):
    _OFF.append(_OFF[-1] + _n)
SIZE = _OFF[-1]


def init_params():
    return np.zeros(SIZE)


def _weights(params):
    return tuple(params[a:b].reshape(shape).tolist() for a, b, shape in zip(_OFF, _OFF[1:], _SHAPES))


def _dot(w, f):
    s = 0.0
    for i in range(len(f)):
        s += w[i] * f[i]
    return s


def _softmax(scores):
    top = max(scores)
    e = [math.exp(s - top) for s in scores]
    total = sum(e)
    return [x / total for x in e]


def _pick(p, u):
    """Which of the choices a random number below 1 falls into."""
    upto = 0.0
    for i, pi in enumerate(p):
        upto += pi
        if u <= upto:
            return i
    return len(p) - 1


class Bot:
    """Plays one match. `probe` samples instead of choosing, and reports what it took."""

    def __init__(self, info, params):
        self.map = _mapdata(info)
        self.w = _weights(np.asarray(params, dtype=np.float64))
        self.jumped = False
        self.held = False
        self.seen = None
        self.present = set()
        self.gone = np.zeros(len(self.map["spots"]), np.int16)
        self.ammo = {}
        self.dist = BIG

    def observe(self, view):
        """What the policy looks at: the inputs of the scores, as short lists. None while dead."""
        me = view["me"]
        if me is None:
            self.jumped = self.held = False
            self.present = set()
            return None
        md = self.map
        width = md["width"]
        turn = view["turn"]
        mx, my = me["x"], me["y"]
        cx, cy = int(mx) >> 5, int(my) >> 5
        cx = 0 if cx < 0 else width - 1 if cx >= width else cx
        cy = 0 if cy < 0 else md["height"] - 1 if cy >= md["height"] else cy
        cell = cy * width + cx

        # --- which pickups are there right now
        present = {(p["x"], p["y"]) for p in view["pickups"]}
        index = md["index"]
        for spot in self.present - present:
            i = index.get(spot)
            if i is not None and abs(spot[0] - mx) < 1000 and abs(spot[1] - my) < 800:
                self.gone[i] = BIG
        for spot in present:
            i = index.get(spot)
            if i is not None:
                self.gone[i] = 0
        self.present = present
        reach = md["fields"][cell] + self.gone
        there = np.flatnonzero(reach < BIG)

        # --- the target: the nearest one, a visible one counts for more
        target, best = None, 1e18
        for o in view["others"]:
            ddx, ddy = o["x"] - mx, o["y"] - my
            score = ddx * ddx + ddy * ddy - (4.0e5 if o["clear"] else 0.0)
            if score < best:
                best, target = score, o
        if target is not None:
            tx, ty = target["x"], target["y"]
            self.seen = (tx, ty, turn)
        elif self.seen is not None and turn - self.seen[2] < 40:
            tx, ty = self.seen[0], self.seen[1]
        else:
            tx = ty = None

        # --- the way there: to the target, to where it was last seen, or else round the pickups
        goals = None
        if tx is not None:
            bx, by = (int(tx) >> 5) // BLOCK, (int(ty) >> 5) // BLOCK
            row = md["block_of"][by * md["bw"] + bx] if 0 <= bx < md["bw"] and 0 <= by < md["height"] else -1
            if row >= 0:
                goals, wayx, wayy = md["goals"][row], md["gx"][row], md["gy"][row]
        if goals is None:
            if len(there):
                # nobody in sight: walk a round of the pickups, so that the whole map gets covered
                i = int(there[(turn // 20) % len(there)])
                goals, wayx, wayy = md["fields"][:, i], md["fx"][:, i], md["fy"][:, i]
            else:
                goals, wayx, wayy = md["goals"][0], md["gx"][0], md["gy"][0]
        navx, navy = wayx[cell] / 127.0, wayy[cell] / 127.0
        here = int(goals[cell])
        self.dist = here

        # --- the best hook: the direction whose tile is furthest along the way
        hx = hy = gain = 0.0
        at = min(max(int(my) >> 4, 0), md["height"] * SUB - 1) * width * SUB + min(
            max(int(mx) >> 4, 0), width * SUB - 1
        )
        cols = md["hook_cell"][at]
        if cols.max() >= 0:
            gains = np.where(cols >= 0, here - goals[np.where(cols >= 0, cols, 0)].astype(np.int32), -1)
            gains = np.where(md["hook_far"][at] <= 380.0, gains, -1)
            k = int(np.argmax(gains))
            if gains[k] > 1:
                hx, hy, gain = COS[k], SIN[k], float(gains[k])
        reach_ = min(gain, 10.0) / 10.0
        hook = me["hook"]
        pull = 0.0
        if hook == "attached":
            # how much closer the tile the hook holds is than the tee; solid tiles count as far
            hcx, hcy = int(me["hook_x"]) >> 5, int(me["hook_y"]) >> 5
            if 0 <= hcx < width and 0 <= hcy < md["height"]:
                there_at = int(goals[hcy * width + hcx])
                if there_at >= BIG:
                    for step in (width, -width, 1, -1):
                        near = hcy * width + hcx + step
                        if 0 <= near < len(goals) and int(goals[near]) < there_at:
                            there_at = int(goals[near])
                pull = max(-1.0, min(1.0, (here - there_at) / 10.0))

        # --- aiming at the target
        weapon = me["weapon"]
        leadx = leady = dirx = diry = near = clear = 0.0
        far = 1.0
        if target is not None:
            dx, dy = tx - mx, ty - my
            d = math.hypot(dx, dy) + 1e-6
            dirx, diry = dx / d, dy / d
            clear = 1.0 if target["clear"] else 0.0
            near = math.exp(-d / 200.0)
            far = min(d / 800.0, 1.0)
            speed = SPEED[weapon]
            if speed > 0.0:
                t = d / speed
                # where the target will be when the shot gets there: it keeps its speed, and falls
                lx, ly = dx + target["vx"] * t, dy + target["vy"] * t
                if not target["grounded"]:
                    ly += 0.25 * t * t
                ly -= DROP[weapon] * (lx * lx + ly * ly)
            else:
                lx, ly = dx, dy
            ln = math.hypot(lx, ly) + 1e-6
            leadx, leady = lx / ln, ly / ln

        # --- pickups worth walking to
        seek = [0.0, 0.0, 0.0]
        for g, members in enumerate(md["groups"]):
            if len(members):
                i = int(members[int(np.argmin(reach[members]))])
                if reach[i] < BIG:
                    seek[g] = md["fx"][cell][i] / 127.0
        health, armor = me["health"], me["armor"]
        hurt, bare = 1.0 - health / 10.0, 1.0 - armor / 10.0
        need = 1.0 if 3 not in me["weapons"] and 4 not in me["weapons"] else 0.3

        # --- what flies at me: where the shot comes closest to where I am going to be
        threat = threatx = 0.0
        mvx, mvy = me["vx"], me["vy"]
        falling = 0.0 if me["grounded"] else 0.25
        for s in view["shots"]:
            rx, ry = mx - s["x"], my - s["y"]
            vx, vy = s["vx"] - mvx, s["vy"] - mvy
            vv = vx * vx + vy * vy
            if vv < 1e-6:
                continue
            span, wide = (100, 135.0) if s["weapon"] == 4 else (40, 60.0)
            t = (rx * vx + ry * vy) / vv
            if t < 0.0 or t > span:
                continue
            px, py = rx - vx * t, ry - vy * t + falling * t * t
            miss = math.hypot(px, py)
            if miss > wide:
                continue
            urge = (1.0 - miss / wide) / (1.0 + t / 10.0)
            threat += urge
            threatx += urge * (px / miss if miss > 1e-3 else -vy / math.sqrt(vv))
        threat = min(threat, 2.0)

        hook = me["hook"]
        self.ammo[weapon] = me["ammo"]
        # the gun and the hammer never run dry for long; the others do, and stay empty
        owned = [w for w in me["weapons"] if w <= 2 or self.ammo.get(w, 5) != 0 or w != weapon]
        return (
            [1.0, clear, reach_],
            [
                navx,
                dirx,
                hx,
                max(-1.0, min(1.0, me["vx"] / 10.0)),
                seek[0] * hurt,
                seek[2] * need,
                max(-1.0, min(1.0, threatx)),
                dirx * near,
                seek[1] * bare,
                -dirx * near * hurt,
            ],
            [
                1.0,
                1.0 if me["grounded"] else 0.0,
                1.0 if me["air_jump"] else 0.0,
                max(-1.0, min(1.0, me["vy"] / 13.0)),
                navy,
                near,
                threat,
            ],
            [
                1.0,
                reach_,
                1.0 if hook == "flying" else 0.0,
                1.0 if hook == "attached" else 0.0,
                pull,
                threat,
                navy,
            ],
            [
                1.0,
                clear,
                near,
                0.0,  # how well the aim points at the target, filled in once the aim is known
                1.0 if me["since_shot"] >= RELOAD[weapon] else 0.0,
                1.0 if weapon == 4 else 0.0,
            ],
            [1.0, near, far, clear],
            (leadx, leady, dirx, diry, navx, navy, hx, hy),
            (weapon, owned, hook),
        )

    def _action(self, seen, pick_move, pick_jump, pick_hook, pick_fire, pick_weapon, ax, ay):
        """Turn the choices into what the game wants."""
        weapon = seen[7][0]
        jump = pick_jump and not self.jumped
        self.jumped = jump
        self.held = pick_hook
        return {
            "move": pick_move,
            "aim_x": ax,
            "aim_y": ay,
            "jump": 1 if jump else 0,
            "fire": 1 if pick_fire else 0,
            "hook": 1 if pick_hook else 0,
            "weapon": pick_weapon if pick_weapon != weapon else 0,
        }

    def tick(self, view):
        seen = self.observe(view)
        if seen is None:
            return None
        cand, move_w, jump_w, hook_w, fire_w, wpn_w = self.w
        ctx, sgn, jumpf, hookf, firef, wpnf, ways, (weapon, owned, hook) = seen
        side = _dot(move_w, sgn)
        pick_move = 1 if side > move_w[SGN] else -1 if -side > move_w[SGN] else 0
        pick_jump = _dot(jump_w, jumpf) > 0.0
        # a throw goes where the hook gains most; once it is out, the aim is free again
        pick_hook = _dot(hook_w, hookf) > 0.0
        if pick_hook and not hook:
            ax, ay = ways[6], ways[7]
        else:
            k = max(range(AIM), key=lambda k: _dot(cand[k], ctx))
            ax = (ways[0], ways[2], ways[4], 0.0, 0.0)[k]
            ay = (ways[1], ways[3], ways[5], -1.0, 1.0)[k]
        firef[3] = ax * ways[0] + ay * ways[1]
        pick_fire = _dot(fire_w, firef) > 0.0
        pick_weapon = self._weapon(seen, wpnf)
        return self._action(seen, pick_move, pick_jump, pick_hook, pick_fire, pick_weapon, ax, ay)

    def _weapon(self, seen, wpnf):
        """The owned weapon with the best score; the one in hand gets a bonus for staying."""
        weapon, owned = seen[7][0], seen[7][1]
        wpn_w = self.w[5]
        best, score = weapon, -1e18
        for w in owned:
            s = _dot(wpn_w[(w - 1) * WPN : w * WPN], wpnf) + (wpn_w[5 * WPN] if w == weapon else 0.0)
            if s > score:
                best, score = w, s
        return best

    def probe(self, seen, rng):
        """Sample an action; return it with the probabilities of every choice."""
        if seen is None:
            return None, None
        cand, move_w, jump_w, hook_w, fire_w, wpn_w = self.w
        ctx, sgn, jumpf, hookf, firef, wpnf, ways, (weapon, owned, hook) = seen
        side = _dot(move_w, sgn)
        p_move = _softmax([side, move_w[SGN], -side])
        pick_move = (1, 0, -1)[_pick(p_move, rng.random())]
        z = _dot(jump_w, jumpf)
        p_jump = 1.0 / (1.0 + math.exp(-z)) if z > -30.0 else 0.0
        pick_jump = rng.random() < p_jump
        z = _dot(hook_w, hookf)
        p_hook = 1.0 / (1.0 + math.exp(-z)) if z > -30.0 else 0.0
        pick_hook = rng.random() < p_hook
        pick_aim = -1
        if pick_hook and not hook:
            ax, ay = ways[6], ways[7]
            p_aim = None
        else:
            p_aim = _softmax([_dot(cand[k], ctx) for k in range(AIM)])
            pick_aim = _pick(p_aim, rng.random())
            ax = (ways[0], ways[2], ways[4], 0.0, 0.0)[pick_aim]
            ay = (ways[1], ways[3], ways[5], -1.0, 1.0)[pick_aim]
        firef[3] = ax * ways[0] + ay * ways[1]
        z = _dot(fire_w, firef)
        p_fire = 1.0 / (1.0 + math.exp(-z)) if z > -30.0 else 0.0
        pick_fire = rng.random() < p_fire
        scores = [
            _dot(wpn_w[(w - 1) * WPN : w * WPN], wpnf) + (wpn_w[5 * WPN] if w == weapon else 0.0)
            for w in owned
        ]
        p_owned = _softmax(scores)
        p_wpn = [0.0] * 5
        for i, w in enumerate(owned):
            p_wpn[w - 1] = p_owned[i]
        pick_weapon = owned[_pick(p_owned, rng.random())]
        action = self._action(seen, pick_move, pick_jump, pick_hook, pick_fire, pick_weapon, ax, ay)
        return action, (
            p_aim,
            p_move,
            p_jump,
            p_hook,
            p_fire,
            p_wpn,
            pick_aim,
            pick_move,
            pick_jump,
            pick_hook,
            pick_fire,
            pick_weapon,
            weapon,
        )


# ---------------------------------------------------------------- learning

HITS, HURT, DEATH, PICKUP, CLOSER, SCORE = 1.0, 0.5, 2.0, 0.3, 0.1, 5.0
GAMMA, RATE, TURNS, BATCH = 0.95, 0.03, 150, 6
ENTROPY = 0.02
CHECK = 25  # updates between two looks at how the tee plays
RIVALS = ("dummy", "self", "fighter", "fighter")


def _rollout(env, theta, foes, seed, rng):
    """One match with a sampling policy: what it chose, what it got, and what it saw."""
    view = env.reset(foes, seed=seed, turns=TURNS)
    bot = Bot(env.info, theta)
    rows, rewards, hp, far, score, done = [], [], 10.0, None, 0, False
    while not done:
        seen = bot.observe(view)
        action, drawn = bot.probe(seen, rng)
        view, done, points = env.step(action)
        reward = HITS * view["hits"]
        me = view["me"]
        if me is None:
            hp, far = 0.0, None
            reward -= DEATH
        else:
            now = me["health"] + me["armor"]
            if now < hp:
                reward -= HURT * (hp - now)
            elif now > hp:
                reward += PICKUP * (now - hp)
            hp = now
            if far is not None:
                reward += CLOSER * max(-4, min(4, far - bot.dist))
            far = bot.dist
        mine = view["scores"][0]["score"]
        reward += SCORE * (mine - score)
        score = mine
        if seen is not None:
            rows.append((seen, drawn))
            rewards.append(reward)
    return rows, rewards


def _gradient(rows, rewards):
    """The policy gradient of the batch, with a linear baseline on the same features."""
    returns = np.zeros(len(rewards))
    g = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        g = rewards[i] + GAMMA * g
        returns[i] = g
    width = CTX + SGN + JUMPF + HOOKF + FIREF + WPN
    phi = np.array(
        [y for seen, _ in rows for f in seen[:6] for y in f], dtype=np.float64
    ).reshape(len(rows), width)
    w = np.linalg.solve(phi.T @ phi + np.eye(width), phi.T @ returns)
    adv = returns - phi @ w
    adv /= adv.std() + 1e-8

    aim_p = np.array([d[0] if d[0] is not None else [0.0] * AIM for _, d in rows])
    move_p = np.array([d[1] for _, d in rows])
    jump_p = np.array([d[2] for _, d in rows])
    hook_p = np.array([d[3] for _, d in rows])
    fire_p = np.array([d[4] for _, d in rows])
    wpn_p = np.array([d[5] for _, d in rows])
    picks = np.array([d[6:] for _, d in rows])
    n = len(rows)
    one = np.zeros((n, AIM))
    chose = picks[:, 0] >= 0  # no aim was chosen while the hook was being thrown
    one[np.arange(n)[chose], picks[chose, 0]] = 1.0
    grad = np.zeros(SIZE)
    grad[_OFF[0] : _OFF[1]] = (((one - aim_p) * (adv * chose)[:, None]).T @ phi[:, 0:CTX]).reshape(-1)
    side = (picks[:, 1] == 1) - move_p[:, 0] - (picks[:, 1] == -1) + move_p[:, 2]
    grad[_OFF[1] : _OFF[2] - 1] = (side * adv) @ phi[:, CTX : CTX + SGN]
    grad[_OFF[2] - 1] = ((picks[:, 1] == 0) - move_p[:, 1]) @ adv
    start = CTX + SGN
    grad[_OFF[2] : _OFF[3]] = ((picks[:, 2] - jump_p) * adv) @ phi[:, start : start + JUMPF]
    start += JUMPF
    grad[_OFF[3] : _OFF[4]] = ((picks[:, 3] - hook_p) * adv) @ phi[:, start : start + HOOKF]
    start += HOOKF
    grad[_OFF[4] : _OFF[5]] = ((picks[:, 4] - fire_p) * adv) @ phi[:, start : start + FIREF]
    start += FIREF
    wone = np.zeros((n, 5))
    wone[np.arange(n), picks[:, 5] - 1] = 1.0
    grad[_OFF[5] : _OFF[5] + 5 * WPN] = (((wone - wpn_p) * adv[:, None]).T @ phi[:, start : start + WPN]).reshape(-1)
    in_hand = np.zeros((n, 5))
    in_hand[np.arange(n), picks[:, 6] - 1] = 1.0
    grad[_OFF[6] - 1] = ((in_hand * wone - in_hand * wpn_p).sum(axis=1)) @ adv

    # keep the tee from settling on one habit too early: a little entropy in every choice
    def spread(p):  # how much a distribution's entropy grows with each of its scores
        with np.errstate(divide="ignore", invalid="ignore"):
            log = np.where(p > 1e-12, np.log(p), 0.0)
        return -p * (log + (-(p * log).sum(axis=1, keepdims=True)))

    e_aim = spread(aim_p)
    grad[_OFF[0] : _OFF[1]] += ENTROPY * (e_aim.T @ phi[:, 0:CTX]).reshape(-1) * chose.mean()
    e_move = spread(move_p)
    grad[_OFF[1] : _OFF[2] - 1] += ENTROPY * ((e_move[:, 0] - e_move[:, 2]) @ phi[:, CTX : CTX + SGN])
    grad[_OFF[2] - 1] += ENTROPY * e_move[:, 1].sum()
    start = CTX + SGN
    for head, p in ((2, jump_p), (3, hook_p), (4, fire_p)):
        z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1.0))
        size = (JUMPF, HOOKF, FIREF)[head - 2]
        grad[_OFF[head] : _OFF[head + 1]] += ENTROPY * (-p * (1 - p) * z) @ phi[:, start : start + size]
        start += size
    e_wpn = spread(wpn_p)
    grad[_OFF[5] : _OFF[5] + 5 * WPN] += ENTROPY * (e_wpn.T @ phi[:, start : start + WPN]).reshape(-1)
    grad[_OFF[6] - 1] += ENTROPY * (e_wpn * in_hand).sum()
    return grad / n


def _validate(env, theta, seeds):
    """How well the tee plays when it takes the best choice every time: the share of duels won.

    The same matches are played at every look, so that the tries can be compared with each other.
    """
    total = 0.0
    for seed in seeds:
        for rival in ("dummy", "fighter"):
            view = env.reset([rival], seed=seed, turns=150)
            bot = Bot(env.info, theta)
            done = False
            while not done:
                view, done, points = env.step(bot.tick(view))
            total += points
    return total


def train(env, params):
    """A policy gradient: sample, see what it earns, move the weights that earned it.

    Every so often the tee plays a few duels the way it will in the contest, and the weights of
    the best of those tries are the ones that are kept.
    """
    rng = np.random.default_rng(20261221)
    theta = np.array(params, dtype=np.float64)
    best, best_score = theta.copy(), -1.0
    first, second = np.zeros_like(theta), np.zeros_like(theta)
    seeds = [int(rng.integers(1 << 30)) for _ in range(5)]
    start, episodes, checks = env.seconds_left, 0, 0
    while True:
        rows, rewards = [], []
        for _ in range(BATCH):
            seed = int(rng.integers(1 << 30))
            rival = RIVALS[episodes % len(RIVALS)]
            foes = [rival] if rival != "self" else [lambda info: Bot(info, theta)]
            r, w = _rollout(env, theta, foes, seed, rng)
            rows += r
            rewards += w
            episodes += 1
        grad = _gradient(rows, rewards)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad * grad
        used = 1.0 - env.seconds_left / start
        rate = RATE * (1.0 - 0.6 * min(1.0, used))
        theta += rate * (first / (1 - 0.9**episodes)) / (np.sqrt(second / (1 - 0.999**episodes)) + 1e-8)
        checks += 1
        # only the second half of the run is looked at: what comes before is not worth keeping
        if checks % CHECK == 0 and used > 0.3:
            score = _validate(env, theta, seeds)
            if score > best_score:
                best, best_score = theta.copy(), score
                env.save(best)
            env.log(
                f"{episodes} matches, {env.ticks_left} turns and {env.seconds_left:.0f} s left, "
                f"reward {np.mean(rewards):.2f}, duels won {score:.1f} of {2 * len(seeds)}, "
                f"best {best_score:.1f}"
            )
    return best
