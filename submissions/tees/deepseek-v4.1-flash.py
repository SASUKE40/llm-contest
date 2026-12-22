"""A learner for Teeworlds: evolution strategies on a mirror-symmetric linear policy.

The policy sees hand-made features (path directions, intercept aim, hook anchor, danger) and
every decision is a learned linear function of them. Training shapes rewards from the views
and mixes opponents in a curriculum.
"""

import math
import random
from collections import deque

import numpy as np

BIG = 255
TILE = 32

_MAPS = {}
_FIELDS = {}

ANCHORS = tuple(
    (-math.pi * k / 10.0, math.cos(-math.pi * k / 10.0), math.sin(-math.pi * k / 10.0))
    for k in range(11)
)

MAPS = ("dm1", "dm3", "dm8", "dm9", "lms1")

# parameter layout (lengths)
N_MOVE, N_AIM, N_JUMP, N_HOOK, N_FIRE, N_WEAP, N_NAV = (
    12, 2, 7, 2, 5, 15, 5
)
N_PARAMS = N_MOVE + N_AIM + N_JUMP + N_HOOK + N_FIRE + N_WEAP + N_NAV

# odd master feature indices
MOVE_O = (0, 1, 2, 3, 8, 10, 11, 12, 15, 16, 17, 18)

# even master feature indices
FIRE_E = (22, 33, 30, 31, 32)

RANGES = {1: 70.0, 2: 550.0, 3: 500.0, 4: 500.0, 5: 800.0}
WEAPON_ID = {"shotgun": 3, "grenade": 4, "laser": 5}

# rewards
R_HIT = 1.2
R_KILL = 5.0
R_DEATH = 8.0
R_HEALTH = 1.5
R_ARMOR = 1.5
R_DAMAGE = 0.3
R_WEAPON = 2.5
R_SWITCH = 0.05
R_APPROACH = 0.0015
R_GOAL = 0.01
R_GOAL_PICK = 0.005
R_TERMINAL = 7.0
R_SUICIDE = 2.0


def init_params():
    return np.zeros(N_PARAMS, dtype=float)


def _map_data(name, rows):
    d = _MAPS.get(name)
    if d is None:
        w, h = len(rows[0]), len(rows)
        walk = bytearray(w * h)
        for y, row in enumerate(rows):
            base = y * w
            for x, ch in enumerate(row):
                if ch == " ":
                    walk[base + x] = 1
        d = _MAPS[name] = (w, h, walk, rows)
    return d


def _field(name, rows, gx, gy):
    key = (name, gx, gy)
    dist = _FIELDS.get(key)
    if dist is not None:
        return dist
    w, h, walk, _ = _map_data(name, rows)
    dist = bytearray([BIG]) * (w * h)
    if 0 <= gx < w and 0 <= gy < h and walk[gy * w + gx]:
        gi = gy * w + gx
        dist[gi] = 0
        q = deque([gi])
        append = q.append
        popleft = q.popleft
        n = w * h
        while q:
            i = popleft()
            nd = dist[i] + 1
            x = i % w
            if x + 1 < w and walk[i + 1] and dist[i + 1] > nd:
                dist[i + 1] = nd
                append(i + 1)
            if x > 0 and walk[i - 1] and dist[i - 1] > nd:
                dist[i - 1] = nd
                append(i - 1)
            if i + w < n and walk[i + w] and dist[i + w] > nd:
                dist[i + w] = nd
                append(i + w)
            if i >= w and walk[i - w] and dist[i - w] > nd:
                dist[i - w] = nd
                append(i - w)
    if len(_FIELDS) > 10000:
        _FIELDS.clear()
    _FIELDS[key] = dist
    return dist


def _free_line(walk, w, h, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy)
    n = int(d // 12) + 1
    for i in range(n + 1):
        t = i / n
        tx = int(x0 + dx * t) // TILE
        ty = int(y0 + dy * t) // TILE
        if tx < 0 or ty < 0 or tx >= w or ty >= h or not walk[ty * w + tx]:
            return False
    return True


def _sexp(x):
    return math.exp(10.0 if x > 10.0 else x)


def _dot(w, f, idx):
    s = 0.0
    for wi, i in zip(w, idx):
        s += wi * f[i]
    return s


class Bot:
    def __init__(self, info, params):
        self.info = info
        self.rows = info["map"]
        self.name = info["map_name"]
        self.w, self.h, self.walk, _ = _map_data(self.name, self.rows)
        self.places = info["pickups"]
        p = np.asarray(params, dtype=float).tolist()
        o = 0
        self.w_move = p[o : o + N_MOVE]; o += N_MOVE
        self.w_aim = p[o : o + N_AIM]; o += N_AIM
        self.w_jump = p[o : o + N_JUMP]; o += N_JUMP
        self.w_hook = p[o : o + N_HOOK]; o += N_HOOK
        self.w_fire = p[o : o + N_FIRE]; o += N_FIRE
        ww = p[o : o + N_WEAP]; o += N_WEAP
        self.w_weapon = [
            [2.0 * math.tanh(ww[k * 3 + j]) for j in range(3)] for k in range(5)
        ]
        self.w_nav = p[o : o + N_NAV]; o += N_NAV

        self.goal_key = None
        self.goal_kind = -1
        self.far = BIG
        self.prev_move = 0
        self.jumped = False
        self.still = 0
        self.shake = 0
        self.last = (0.0, 0.0)
        self.reach = -1
        self.best_far = BIG
        self.no_prog = 0
        self.last_foe = None

    def tick(self, view):
        me = view["me"]
        if me is None:
            self.goal_key = None
            self.goal_kind = -1
            self.far = BIG
            self.prev_move = 0
            self.jumped = False
            self.still = 0
            self.shake = 0
            self.reach = -1
            self.best_far = BIG
            self.no_prog = 0
            return None

        w, h, walk, rows = self.w, self.h, self.walk, self.rows
        mx, my = me["x"], me["y"]
        health, armor = me["health"], me["armor"]
        weapons = me["weapons"]
        cur_weapon = me["weapon"]
        hook_state = me["hook"]
        attached = hook_state == "attached"
        flying = hook_state == "flying"
        grounded = 1.0 if me["grounded"] else 0.0
        air_jump = 1.0 if me["air_jump"] else 0.0
        hx_t = int(mx) // TILE
        hy_t = int(my) // TILE
        if hx_t < 0: hx_t = 0
        elif hx_t >= w: hx_t = w - 1
        if hy_t < 0: hy_t = 0
        elif hy_t >= h: hy_t = h - 1

        # nearest enemy
        foes = view["others"]
        foe = None
        if foes:
            best = 1e30
            for t in foes:
                d2 = (t["x"] - mx) ** 2 + (t["y"] - my) ** 2
                if d2 < best:
                    best = d2
                    foe = t
        if foe is not None:
            dx = foe["x"] - mx
            dy = foe["y"] - my
            d = math.sqrt(dx * dx + dy * dy) or 1e-6
            edx, edy = dx / d, dy / d
            clear = 1.0 if foe["clear"] else 0.0
            evx = foe["vx"] / 10.0
            evy = foe["vy"] / 10.0
            eground = 1.0 if foe["grounded"] else 0.0
            eweapon = foe["weapon"]
            eaim = foe["aim"]
            align = math.cos(eaim) * (-edx) + math.sin(eaim) * (-edy)
            aiming = 1.0 if (clear and align > 0.93) else 0.0
            enemy_aim_x = math.cos(eaim)
            strong = 1.0 if eweapon in (3, 4, 5) else 0.0
            d0 = math.exp(-d / 50.0)
            d1 = math.exp(-d / 120.0)
            d2 = math.exp(-d / 350.0)
            d3 = math.exp(-d / 800.0)
            d150 = math.exp(-d / 150.0)
            d500 = math.exp(-d / 500.0)
            d250 = math.exp(-d / 250.0)
            evx_n = foe["vx"] / 10.0
        else:
            dx = dy = 0.0
            d = 1e6
            edx = edy = clear = evx = evy = eground = 0.0
            aiming = enemy_aim_x = strong = 0.0
            d0 = d1 = d2 = d3 = d150 = d500 = d250 = 0.0
            evx_n = 0.0

        if foe is not None:
            self.last_foe = (foe["x"], foe["y"], view["turn"])

        # pickups that can be taken now
        pool = view["pickups"]
        near_health = near_armor = near_weapon = None
        best_h = best_a = best_w = 1e30
        best_p = 1e30
        for pk in (pool if pool else self.places):
            dd = (pk["x"] - mx) ** 2 + (pk["y"] - my) ** 2
            if dd < best_p:
                best_p = dd
        for pk in pool:
            px = pk["x"] - mx
            py = pk["y"] - my
            dd = px * px + py * py
            kind = pk["kind"]
            if kind == "health":
                if dd < best_h:
                    best_h = dd
                    near_health = pk
            elif kind == "armor":
                if dd < best_a:
                    best_a = dd
                    near_armor = pk
            else:
                wid = WEAPON_ID.get(kind)
                if wid is not None and wid not in weapons and dd < best_w:
                    best_w = dd
                    near_weapon = pk

        # navigation goal choice (learned scorer, positive attractions)
        cur_goal = self.goal_key
        wn = self.w_nav
        w_enemy = _sexp(wn[0])
        w_near = wn[1]
        w_consume = _sexp(wn[2])
        w_hyst = _sexp(wn[3])
        w_weapon = _sexp(wn[4])
        best_s = -1e30
        goal_kind = -1
        goal_x = goal_y = 0.0
        nav_is_enemy = nav_is_pickup = 0.0
        if foe is not None:
            cur = 1.0 if (cur_goal is not None and cur_goal[0] == 0) else 0.0
            best_s = w_enemy + w_near * d150 + w_hyst * cur
            goal_kind = 0
            goal_x, goal_y = foe["x"], foe["y"]
            nav_is_enemy = 1.0
        if near_health is not None and health < 10:
            dh = math.sqrt(best_h)
            need = 1.0 - health / 10.0
            gx0 = min(w - 1, max(0, int(near_health["x"]) // TILE))
            gy0 = min(h - 1, max(0, int(near_health["y"]) // TILE))
            cur = 1.0 if cur_goal == (1, gx0, gy0) else 0.0
            sc = w_consume * need * need * math.exp(-dh / 200.0) + w_hyst * cur
            if sc > best_s:
                best_s = sc
                goal_kind = 1
                goal_x, goal_y = near_health["x"], near_health["y"]
                nav_is_enemy = 0.0
                nav_is_pickup = 1.0
        if near_armor is not None and armor < 10:
            da = math.sqrt(best_a)
            need = 1.0 - armor / 10.0
            gx0 = min(w - 1, max(0, int(near_armor["x"]) // TILE))
            gy0 = min(h - 1, max(0, int(near_armor["y"]) // TILE))
            cur = 1.0 if cur_goal == (2, gx0, gy0) else 0.0
            sc = w_consume * need * need * math.exp(-da / 200.0) + w_hyst * cur
            if sc > best_s:
                best_s = sc
                goal_kind = 2
                goal_x, goal_y = near_armor["x"], near_armor["y"]
                nav_is_enemy = 0.0
                nav_is_pickup = 1.0
        if near_weapon is not None:
            dw = math.sqrt(best_w)
            gx0 = min(w - 1, max(0, int(near_weapon["x"]) // TILE))
            gy0 = min(h - 1, max(0, int(near_weapon["y"]) // TILE))
            cur = 1.0 if cur_goal == (3, gx0, gy0) else 0.0
            sc = w_weapon * math.exp(-dw / 300.0) + w_hyst * cur
            if sc > best_s:
                best_s = sc
                goal_kind = 3
                goal_x, goal_y = near_weapon["x"], near_weapon["y"]
                nav_is_enemy = 0.0
                nav_is_pickup = 1.0
        if goal_kind < 0:
            lf = self.last_foe
            if lf is not None:
                if view["turn"] - lf[2] > 100 or (lf[0] - mx) ** 2 + (lf[1] - my) ** 2 < 1600:
                    self.last_foe = lf = None
            if lf is not None:
                goal_kind = 4
                goal_x, goal_y = lf[0], lf[1]
            else:
                far_any = None
                best_d = -1.0
                for pk in self.places:
                    dd = (pk["x"] - mx) ** 2 + (pk["y"] - my) ** 2
                    if dd > best_d:
                        best_d = dd
                        far_any = pk
                if far_any is not None:
                    goal_kind = 4
                    goal_x, goal_y = far_any["x"], far_any["y"]
                    nav_is_pickup = 1.0

        # path finding towards the chosen goal
        way_x = way_y = 0.0
        far = BIG
        climb = 0.0
        dist = None
        steps_here = BIG
        if goal_kind >= 0:
            gx = int(goal_x) // TILE
            gy = int(goal_y) // TILE
            if gx < 0: gx = 0
            elif gx >= w: gx = w - 1
            if gy < 0: gy = 0
            elif gy >= h: gy = h - 1
            dist = _field(self.name, rows, gx, gy)
            here_idx = hy_t * w + hx_t
            steps_here = dist[here_idx]
            if steps_here >= BIG:
                way_x = max(-1.0, min(1.0, (goal_x - mx) / 64.0))
                way_y = max(-1.0, min(1.0, (goal_y - my) / 64.0))
                far = 30
            else:
                cx, cy = hx_t, hy_t
                bx, by = cx, cy
                for _ in range(9):
                    if cx == gx and cy == gy:
                        break
                    ci = cy * w + cx
                    cd = dist[ci]
                    nx_b, ny_b, nd_b = cx, cy, cd
                    if cx + 1 < w:
                        nd = dist[ci + 1]
                        if nd < nd_b: nx_b, ny_b, nd_b = cx + 1, cy, nd
                    if cx > 0:
                        nd = dist[ci - 1]
                        if nd < nd_b: nx_b, ny_b, nd_b = cx - 1, cy, nd
                    if cy + 1 < h:
                        nd = dist[ci + w]
                        if nd < nd_b: nx_b, ny_b, nd_b = cx, cy + 1, nd
                    if cy > 0:
                        nd = dist[ci - w]
                        if nd < nd_b: nx_b, ny_b, nd_b = cx, cy - 1, nd
                    if nd_b >= cd:
                        break
                    tx = nx_b * TILE + 16
                    ty = ny_b * TILE + 16
                    if not _free_line(walk, w, h, mx, my, tx, ty):
                        break
                    cx, cy = nx_b, ny_b
                    bx, by = cx, cy
                way_x = max(-1.0, min(1.0, (bx * TILE + 16 - mx) / 64.0))
                way_y = max(-1.0, min(1.0, (by * TILE + 16 - my) / 64.0))
                far = steps_here
                # does the path climb soon?
                tx_, ty_ = hx_t, hy_t
                top = hy_t - 3
                for _ in range(14):
                    if tx_ == gx and ty_ == gy:
                        break
                    ti = ty_ * w + tx_
                    td = dist[ti]
                    nx_b, ny_b, nd_b = tx_, ty_, td
                    if tx_ + 1 < w:
                        nd = dist[ti + 1]
                        if nd < nd_b: nx_b, ny_b, nd_b = tx_ + 1, ty_, nd
                    if tx_ > 0:
                        nd = dist[ti - 1]
                        if nd < nd_b: nx_b, ny_b, nd_b = tx_ - 1, ty_, nd
                    if ty_ + 1 < h:
                        nd = dist[ti + w]
                        if nd < nd_b: nx_b, ny_b, nd_b = tx_, ty_ + 1, nd
                    if ty_ > 0:
                        nd = dist[ti - w]
                        if nd < nd_b: nx_b, ny_b, nd_b = tx_, ty_ - 1, nd
                    if nd_b >= td:
                        break
                    tx_, ty_ = nx_b, ny_b
                    if ty_ <= top:
                        climb = 1.0
                        break

        self.goal_kind = goal_kind
        if goal_kind >= 0:
            self.goal_key = (goal_kind, int(goal_x) // TILE, int(goal_y) // TILE)
            self.far = far
        else:
            self.goal_key = None
            self.far = BIG
        if self.goal_key != cur_goal:
            self.best_far = far if far < BIG else BIG
            self.no_prog = 0
            self.reach = -1
        elif far < BIG:
            if far < self.best_far:
                self.best_far = far
                self.no_prog = 0
            else:
                self.no_prog += 1

        # wall ahead in the direction we want to move
        wall_ahead = 0.0
        md = 1 if way_x > 0.08 else (-1 if way_x < -0.08 else 0)
        if md:
            ax = int(mx + 24 * md) // TILE
            ay = hy_t
            if ax < 0 or ax >= w or not walk[ay * w + ax]:
                wall_ahead = 1.0

        # hook anchor scan (only when the hook is free)
        anchor_present = 0.0
        anchor_cos = anchor_sin = 0.0
        anchor_gain = 0.0
        anchor_reach = -1
        if not attached and not flying and dist is not None and steps_here < BIG:
            best_gain = 2
            bca = bsa = 0.0
            bleft = BIG
            for _, ca, sa in ANCHORS:
                dd = 24.0
                px = mx + 24.0 * ca
                py = my + 24.0 * sa
                sx = 16.0 * ca
                sy = 16.0 * sa
                before = -1
                while dd <= 370.0:
                    tx = int(px) // TILE
                    ty = int(py) // TILE
                    if tx < 0 or tx >= w or ty < 0 or ty >= h:
                        break
                    ti = ty * w + tx
                    if walk[ti]:
                        before = ti
                        dd += 16.0
                        px += sx
                        py += sy
                    else:
                        if rows[ty][tx] == "#" and dd > 90.0 and before >= 0:
                            gain = steps_here - dist[before]
                            if gain > best_gain:
                                best_gain = gain
                                bca, bsa = ca, sa
                                bleft = dist[before]
                        break
            if best_gain > 2:
                anchor_present = 1.0
                anchor_cos, anchor_sin = bca, bsa
                anchor_gain = min(best_gain, 10) / 10.0
                anchor_reach = bleft

        # hook geometry
        hook_dir_x = 0.0
        hook_dist_norm = 0.0
        hook_remain = 0.0
        if attached:
            hdx = me["hook_x"] - mx
            hdy = me["hook_y"] - my
            hd = math.hypot(hdx, hdy)
            if hd > 1e-6:
                hook_dir_x = hdx / hd
            hook_dist_norm = min(hd, 380.0) / 380.0
            if self.reach >= 0 and steps_here < BIG:
                hook_remain = max(-1.0, min(1.0, (steps_here - self.reach) / 5.0))

        # stuck detection
        if math.hypot(mx - self.last[0], my - self.last[1]) < 4.0:
            self.still += 1
        else:
            self.still = 0
        self.last = (mx, my)
        if self.still > 8:
            self.shake = 6
            self.still = 0
        if self.no_prog > 10:
            self.shake = max(self.shake, 4)
            self.no_prog = 0
            self.best_far = far if far < BIG else BIG
        stuck = 0.0
        stuck_dir = 0.0
        if self.shake > 0:
            self.shake -= 1
            stuck = 1.0
            stuck_dir = 1.0 if (self.shake & 1) else -1.0

        # incoming danger and dodge direction
        danger = 0.0
        ddx = 0.0
        ddy = 0.0
        for s in view["shots"]:
            rx = s["x"] - mx
            ry = s["y"] - my
            svx, svy = s["vx"], s["vy"]
            if s["weapon"] == 4:
                if svx * rx + svy * ry < 0.0:
                    dd = math.hypot(rx, ry)
                    if 1.0 < dd < 160.0:
                        wt = 1.0 - dd / 160.0
                        ddx -= wt * rx / dd
                        ddy -= wt * ry / dd
                        danger += wt
                continue
            sp2 = svx * svx + svy * svy
            if sp2 < 1.0:
                continue
            t = -(rx * svx + ry * svy) / sp2
            if t < 0.0 or t > 20.0:
                continue
            miss = math.hypot(rx + svx * t, ry + svy * t)
            if miss > 32.0:
                continue
            wt = (1.0 - miss / 32.0) * math.exp(-t / 8.0)
            cross = rx * svy - ry * svx
            sg = 1.0 if cross >= 0.0 else -1.0
            inv = 1.0 / math.sqrt(sp2)
            ddx += wt * (-sg * svy * inv)
            ddy += wt * (sg * svx * inv)
            danger += wt
        if danger > 1.0:
            danger = 1.0
        dodge_x = max(-1.0, min(1.0, ddx))
        dodge_y = max(-1.0, min(1.0, ddy))

        # weapon choice (keep the current one unless another scores clearly higher)
        wv = self.w_weapon
        wnear = math.exp(-d / 70.0)
        wmid = math.exp(-d / 250.0)
        wfar = min(d, 800.0) / 800.0
        best_k = cur_weapon
        row = wv[cur_weapon - 1]
        best_logit = row[0] * wnear + row[1] * wmid + row[2] * wfar
        for k in weapons:
            if k == cur_weapon:
                continue
            row = wv[k - 1]
            s = row[0] * wnear + row[1] * wmid + row[2] * wfar
            if s > best_logit + 0.3:
                best_logit = s
                best_k = k
        eff = best_k
        weapon_out = best_k if best_k != cur_weapon else 0

        # intercept direction for the effective weapon
        if foe is not None:
            if eff in (2, 3, 4):
                speed = 44.0 if eff == 2 else (55.0 if eff == 3 else 20.0)
                t = d / speed
                fall = 0.0 if eground > 0.5 else 0.25 * t * t
                lx = dx + foe["vx"] * t
                ly = dy + foe["vy"] * t + fall
                if eff == 4:
                    ly -= 7.0 * (t * speed) ** 2 / 10000.0
                ld = math.hypot(lx, ly) or 1e-6
                ldx, ldy = lx / ld, ly / ld
            else:
                ldx, ldy = edx, edy
        else:
            ldx = ldy = 0.0

        # weapon-specific close-range gates
        if clear > 0.5:
            grenade_close = 1.0 if (eff == 4 and d < 150.0) else 0.0
            hammer_close = 1.0 if (eff == 1 and d < 60.0) else 0.0
            shotgun_close = 1.0 if (eff == 3 and d < 260.0) else 0.0
            range_ok = 1.0 if (foe is not None and d < RANGES.get(eff, 550.0)) else 0.0
        else:
            grenade_close = hammer_close = shotgun_close = range_ok = 0.0

        # master feature vectors
        d_near = d150
        edx_near = edx * clear * d_near
        edx_far = edx * clear * d500
        weak_retreat = edx * (1.0 - (health + armor) / 10.0) * d250
        O = [
            me["vx"] / 10.0,             # 0
            float(self.prev_move),       # 1
            stuck_dir,                   # 2
            edx,                         # 3
            edx * clear,                 # 4
            evx_n,                       # 5
            ldx * clear,                 # 6
            edx * (1.0 - clear),         # 7
            way_x,                       # 8
            anchor_cos * anchor_present, # 9
            dodge_x,                     # 10
            edx_near,                    # 11
            edx_far,                     # 12
            hook_dir_x,                  # 13
            enemy_aim_x,                 # 14
            aiming * self.prev_move,     # 15
            weak_retreat,                # 16
            self.prev_move * clear,      # 17
            edx * clear * strong,        # 18
        ]
        E = [
            1.0,                                   # 0
            me["vy"] / 10.0,                       # 1
            grounded,                              # 2
            air_jump,                              # 3
            health / 10.0,                         # 4
            armor / 10.0,                          # 5
            (health + armor) / 10.0,               # 6
            1.0 - (health + armor) / 10.0,         # 7
            edy,                                   # 8
            edy * clear,                           # 9
            evy,                                   # 10
            ldy * clear,                           # 11
            edy * (1.0 - clear),                   # 12
            way_y,                                 # 13
            anchor_sin * anchor_present,           # 14
            anchor_gain,                           # 15
            1.0 if attached else 0.0,              # 16
            1.0 if flying else 0.0,                # 17
            hook_dist_norm,                        # 18
            d1,                                    # 19
            d2,                                    # 20
            d3,                                    # 21
            clear,                                 # 22
            wall_ahead,                            # 23
            climb,                                 # 24
            min(far, 20) / 20.0 if far < BIG else 1.0,  # 25
            danger,                                # 26
            dodge_y,                               # 27
            aiming,                                # 28
            stuck,                                 # 29
            grenade_close,                         # 30
            hammer_close,                          # 31
            shotgun_close,                         # 32
            range_ok,                              # 33
            clear * d1,                            # 34
            clear * d2,                            # 35
            clear * d3,                            # 36
            anchor_present,                        # 37
            strong,                                # 38
            eground,                               # 39
            nav_is_enemy,                          # 40
            nav_is_pickup,                         # 41
            hook_remain,                           # 42
            math.exp(-math.sqrt(best_p) / 250.0) if best_p < 1e29 else 0.0,  # 43
        ]

        move_s = _dot(self.w_move, O, MOVE_O)
        if move_s > 0.1:
            move = 1
        elif move_s < -0.1:
            move = -1
        else:
            move = 0
        wa0, wa1 = self.w_aim
        ax = wa0 * (ldx * clear) + wa1 * (edx * (1.0 - clear))
        ay = wa0 * (ldy * clear) + wa1 * (edy * (1.0 - clear))
        wj = self.w_jump
        apex = 1.0 if (grounded < 0.5 and me["vy"] > -2.0) else 0.0
        jump_s = (
            _sexp(wj[0]) * max(0.0, -way_y)
            + _sexp(wj[1]) * climb
            + _sexp(wj[2]) * wall_ahead
            + _sexp(wj[3]) * stuck
            + _sexp(wj[4]) * danger
            + _sexp(wj[5]) * aiming
            + _sexp(wj[6]) * apex
        )
        w_gain = _sexp(self.w_hook[0])
        hax = w_gain * (anchor_cos * anchor_present)
        hay = w_gain * (anchor_sin * anchor_present)
        f_active = 1.0 if flying else 0.0
        if attached:
            f_active += max(-1.0, min(1.0, hook_remain)) - stuck
            if hook_dist_norm < 0.13:
                f_active -= 1.0
        hook_s = w_gain * anchor_gain + self.w_hook[1] * f_active
        fire_s = _dot(self.w_fire, E, FIRE_E)

        if abs(ax) + abs(ay) < 1e-9:
            if foe is not None:
                ax, ay = edx, edy
            else:
                ax, ay = 1.0, 0.0
        if abs(hax) + abs(hay) < 1e-9:
            if anchor_present:
                hax, hay = anchor_cos, anchor_sin
            elif abs(way_x) + abs(way_y) > 1e-9:
                hax, hay = way_x, way_y
            else:
                hax, hay = 1.0, 0.0

        want_jump = jump_s > 1.0
        self.jumped = bool(want_jump and not self.jumped)
        want_hook = hook_s > 0.05
        want_fire = fire_s > 0.05

        pressing = want_hook and hook_state == ""
        if pressing:
            self.reach = anchor_reach
            aim_x, aim_y = hax, hay
        else:
            aim_x, aim_y = ax, ay

        self.prev_move = move
        return {
            "move": move,
            "aim_x": float(aim_x),
            "aim_y": float(aim_y),
            "jump": 1 if self.jumped else 0,
            "fire": 1 if want_fire else 0,
            "hook": 1 if want_hook else 0,
            "weapon": int(weapon_out),
        }


def episode(env, params, rival, map_name, seed, turns):
    random.seed(seed & 0x7FFFFFFF)
    view = env.reset([rival], seed=seed, map=map_name, turns=turns)
    bot = Bot(env.info, params)
    my_id = env.info["id"]
    reward = 0.0
    prev_alive = False
    prev_h = prev_a = 0
    prev_kills = prev_deaths = prev_score = 0
    ever_owned = set()
    prev_goal = None
    prev_far = None
    prev_enemy_d = None
    while True:
        action = bot.tick(view)
        switched = bool(action and action.get("weapon"))
        view, done, points = env.step(action)
        me = view["me"]
        sc = view["scores"][my_id]
        r = R_HIT * view["hits"] - (R_SWITCH if switched else 0.0)
        dk = sc["kills"] - prev_kills
        if dk > 0:
            r += R_KILL * dk
        dd = sc["deaths"] - prev_deaths
        if dd > 0:
            r -= R_DEATH * dd
        ds = sc["score"] - prev_score
        if ds < 0:
            r += R_SUICIDE * ds
        prev_kills, prev_deaths, prev_score = sc["kills"], sc["deaths"], sc["score"]
        if me is not None:
            if prev_alive:
                gain = max(0, me["health"] - prev_h) * (1.0 - prev_h / 10.0) * R_HEALTH + max(
                    0, me["armor"] - prev_a
                ) * (1.0 - prev_a / 10.0) * R_ARMOR
                loss = max(0, prev_h - me["health"]) + max(0, prev_a - me["armor"])
                r += gain - R_DAMAGE * loss
            for wp in me["weapons"]:
                if wp not in ever_owned:
                    ever_owned.add(wp)
                    if wp > 2:
                        r += R_WEAPON
            if view["others"]:
                et = min(view["others"], key=lambda t: (t["x"] - me["x"]) ** 2 + (t["y"] - me["y"]) ** 2)
                ed = math.hypot(et["x"] - me["x"], et["y"] - me["y"])
                if prev_alive and prev_enemy_d is not None:
                    diff = prev_enemy_d - ed
                    if diff > 50.0: diff = 50.0
                    elif diff < -50.0: diff = -50.0
                    r += R_APPROACH * diff
                prev_enemy_d = ed
            else:
                prev_enemy_d = None
            gk = (0,) if bot.goal_kind == 0 else bot.goal_key
            if gk is not None and gk == prev_goal and prev_far is not None and bot.far < BIG:
                diff = prev_far - bot.far
                if diff > 2: diff = 2
                elif diff < -2: diff = -2
                r += (R_GOAL if bot.goal_kind == 0 else R_GOAL_PICK) * diff
            if bot.goal_kind >= 0:
                prev_goal = gk
                prev_far = bot.far
            else:
                prev_goal = None
                prev_far = None
            prev_h, prev_a = me["health"], me["armor"]
            prev_alive = True
        else:
            prev_alive = False
            prev_goal = None
            prev_far = None
            prev_enemy_d = None
        reward += r
        if done:
            break
    mine = view["scores"][my_id]
    best_other = max((s["score"] for j, s in enumerate(view["scores"]) if j != my_id), default=0)
    reward += R_TERMINAL * points + 0.5 * (mine["score"] - best_other)
    return reward, points


PAIRS = 16
TURNS = 120
SIGMA_START = 0.25
SIGMA_END = 0.08
LR = 0.15


def train(env, params):
    rng = np.random.default_rng(12345)
    params = np.array(params, dtype=float)
    env.save(params)
    start = env.seconds_left
    start_ticks = env.ticks_left
    gen = 0
    recent = deque(maxlen=160)
    while True:
        frac = 1.0 - env.seconds_left / start if start > 0 else 1.0
        tf = 1.0 - env.ticks_left / start_ticks if start_ticks > 0 else 0.0
        if tf > frac:
            frac = tf
        if gen < 8:
            rival = "dummy"
        elif gen < 16:
            rival = "hunter"
        else:
            u = rng.random()
            rival = "fighter" if u < 0.7 else ("hunter" if u < 0.85 else "dummy")
        map_name = MAPS[int(rng.integers(len(MAPS)))]
        seed = int(rng.integers(1 << 30))
        sigma = SIGMA_END + (SIGMA_START - SIGMA_END) * (1.0 - frac)
        eps = rng.standard_normal((PAIRS, params.size))
        scores = np.empty(2 * PAIRS)
        for i in range(PAIRS):
            rp, pp = episode(env, params + sigma * eps[i], rival, map_name, seed, TURNS)
            rm, pm = episode(env, params - sigma * eps[i], rival, map_name, seed, TURNS)
            scores[i] = rp
            scores[PAIRS + i] = rm
            recent.append(pp)
            recent.append(pm)
        order = scores.argsort()
        ranks = np.empty(2 * PAIRS)
        ranks[order] = np.arange(2 * PAIRS) / (2 * PAIRS - 1) - 0.5
        diff = ranks[:PAIRS] - ranks[PAIRS:]
        grad = (diff @ eps) / (2 * PAIRS * sigma)
        params = np.clip(params + LR * grad, -12.0, 12.0)
        gen += 1
        env.save(params)
        if gen % 5 == 0:
            env.log(
                f"gen {gen} frac {frac:.2f} left {env.ticks_left} rival {rival} map {map_name} "
                f"points {np.mean(recent):.3f} reward {scores.mean():.2f}"
            )
