"""Reinforcement learning Teeworlds bot (neon): pure-NumPy PPO with per-head clipped surrogate,
causal head-activity gradient masking (including fire-gated weapon & aim credit assignment),
4-stage performance-gated curriculum with active self-play league,
18-ray hook tables (16 uniform + steep-up shaft rays), exact Teeworlds 0.7.5 ballistic/hitscan lead anchors,
usable-only health/armor routing, and diminishing-armor damage-aligned reward shaping.
"""

from collections import deque
import math
import numpy as np

OBS_DIM = 104
HID1 = 128
HID2 = 64

# Actor heads: move(3), jump(2), fire(2), weapon(5), combat_aim(4), hook_act(5) = 21 logits
N_MOVE = 3
N_JUMP = 2
N_FIRE = 2
N_WEAPON = 5
N_CAIM = 4
N_HACT = 5
ACT_OUT = N_MOVE + N_JUMP + N_FIRE + N_WEAPON + N_CAIM + N_HACT

# 16 uniform rays + 2 steep-up rays (-85 deg, -95 deg) for climbing narrow vertical shafts
HOOK_ANGLES = [k * (2.0 * math.pi / 16) for k in range(16)] + [
    math.radians(-85.0),
    math.radians(-95.0),
]
N_HOOK_RAYS = len(HOOK_ANGLES)
HOOK_COS = [math.cos(a) for a in HOOK_ANGLES]
HOOK_SIN = [math.sin(a) for a in HOOK_ANGLES]

RAY8_DX = (1, 1, 0, -1, -1, -1, 0, 1)
RAY8_DY = (0, -1, -1, -1, 0, 1, 1, 1)
RAY8_FLIP = (4, 3, 2, 1, 0, 7, 6, 5)

WEAPON_SPEED = (0.0, 9999.0, 44.0, 55.0, 20.0, 9999.0)
WEAPON_RELOAD = (0, 6, 6, 25, 25, 40)
WEAPON_HIT_REW = (0.0, 1.35, 0.50, 0.50, 2.20, 2.50)
PICKUP_WPN_KIND = {"shotgun": 3, "grenade": 4, "laser": 5}
PICKUP_WPN_VAL = {"shotgun": 0.75, "grenade": 0.85, "laser": 1.0}

_MAP_CACHE = {}
_HMASK_ACTIVE = (True, True, False, False, False)


class _MapData:
    """Precomputed static map geometry, playable-component shortest-path tables, and 18-ray hook tables."""

    def __init__(self, info):
        rows = info["map"]
        self.H = len(rows)
        self.W = len(rows[0])
        self.size = self.H * self.W
        H, W = self.H, self.W

        grid = np.zeros((H, W), dtype=np.uint8)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == "#":
                    grid[y, x] = 1
                elif ch == "=":
                    grid[y, x] = 2
                elif ch == "x":
                    grid[y, x] = 3
        self.grid = grid
        gf = grid.ravel().tolist()
        self.gf = gf

        playable = [False] * self.size
        q = deque()
        for p in info["pickups"]:
            px = max(0, min(W - 1, int(p["x"] // 32)))
            py = max(0, min(H - 1, int(p["y"] // 32)))
            idx = py * W + px
            if gf[idx] == 0 and not playable[idx]:
                playable[idx] = True
                q.append(idx)
        while q:
            u = q.popleft()
            ux, uy = u % W, u // W
            if uy > 0 and gf[u - W] == 0 and not playable[u - W]:
                playable[u - W] = True
                q.append(u - W)
            if uy + 1 < H and gf[u + W] == 0 and not playable[u + W]:
                playable[u + W] = True
                q.append(u + W)
            if ux > 0 and gf[u - 1] == 0 and not playable[u - 1]:
                playable[u - 1] = True
                q.append(u - 1)
            if ux + 1 < W and gf[u + 1] == 0 and not playable[u + 1]:
                playable[u + 1] = True
                q.append(u + 1)
        self.playable = playable

        nearest_air = list(range(self.size))
        for y in range(H):
            row_off = y * W
            for x in range(W):
                idx = row_off + x
                if playable[idx]:
                    continue
                best = idx
                found = False
                for r in (1, 2, 3):
                    for dy in range(-r, r + 1):
                        ny = y + dy
                        if ny < 0 or ny >= H:
                            continue
                        for dx in range(-r, r + 1):
                            nx = x + dx
                            if 0 <= nx < W and playable[ny * W + nx]:
                                best = ny * W + nx
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                nearest_air[idx] = best
        self.nearest_air = nearest_air

        ys, xs = np.mgrid[0:H, 0:W]
        cx = xs.astype(np.float32) + 0.5
        cy = ys.astype(np.float32) + 0.5
        hook_before = np.full((H, W, N_HOOK_RAYS), -1, dtype=np.int32)
        hook_dist = np.zeros((H, W, N_HOOK_RAYS), dtype=np.float32)
        steps = np.arange(1, 24, dtype=np.float32) * 0.5
        for k in range(N_HOOK_RAYS):
            dx = HOOK_COS[k]
            dy = HOOK_SIN[k]
            done = grid != 0
            prev_idx = (ys * W + xs).astype(np.int32)
            res = np.full((H, W), -1, dtype=np.int32)
            dist_hit = np.zeros((H, W), dtype=np.float32)
            for s in steps:
                tx = np.floor(cx + dx * s).astype(np.int32)
                ty = np.floor(cy + dy * s).astype(np.int32)
                oob = (tx < 0) | (tx >= W) | (ty < 0) | (ty >= H)
                tx_c = np.clip(tx, 0, W - 1)
                ty_c = np.clip(ty, 0, H - 1)
                cell = grid[ty_c, tx_c]
                hit = (~done) & (oob | (cell != 0))
                grip = hit & (~oob) & (cell == 1)
                res[grip] = prev_idx[grip]
                dist_hit[grip] = s
                done |= hit
                active = ~done
                prev_idx[active] = ty_c[active] * W + tx_c[active]
                if done.all():
                    break
            hook_before[:, :, k] = res
            hook_dist[:, :, k] = dist_hit

        hook_valid = [None] * self.size
        hook_up_l = [None] * self.size
        hook_up_r = [None] * self.size
        has_up_hook = [False] * self.size
        for y in range(H):
            row_off = y * W
            for x in range(W):
                idx = row_off + x
                if not playable[idx]:
                    hook_valid[idx] = ()
                    continue
                hb = hook_before[y, x]
                hd = hook_dist[y, x]
                seen_b = {}
                best_l = None
                best_l_sc = 0.25
                best_r = None
                best_r_sc = 0.25
                for k in range(N_HOOK_RAYS):
                    b = int(hb[k])
                    d_hit = float(hd[k])
                    if b >= 0 and playable[b] and d_hit >= 1.0:
                        ck, sk = HOOK_COS[k], HOOK_SIN[k]
                        if b not in seen_b:
                            seen_b[b] = (ck, sk)
                        if -sk > 0.30 and d_hit >= 2.5:
                            sc_r = -sk + 0.50 * ck
                            sc_l = -sk - 0.50 * ck
                            if sc_r > best_r_sc:
                                best_r_sc = sc_r
                                best_r = (ck, sk)
                            if sc_l > best_l_sc:
                                best_l_sc = sc_l
                                best_l = (ck, sk)
                hook_valid[idx] = tuple((b, v[0], v[1]) for b, v in seen_b.items())
                hook_up_l[idx] = best_l
                hook_up_r[idx] = best_r
                has_up_hook[idx] = (best_l is not None) or (best_r is not None)
        self.hook_valid = hook_valid
        self.hook_up_l = hook_up_l
        self.hook_up_r = hook_up_r

        height_above_floor = [99] * self.size
        for x in range(W):
            h_cur = 99
            for y in range(H - 1, -1, -1):
                idx = y * W + x
                c = gf[idx]
                if c == 1 or c == 2:
                    h_cur = 0
                elif c == 3:
                    h_cur = 99
                else:
                    h_cur = min(99, h_cur + 1)
                height_above_floor[idx] = h_cur

        adj_rev_1 = [[] for _ in range(self.size)]
        adj_rev_2 = [[] for _ in range(self.size)]
        adj_4 = [[] for _ in range(self.size)]
        for y in range(H):
            row_off = y * W
            for x in range(W):
                idx = row_off + x
                if not playable[idx]:
                    continue
                nb4 = adj_4[idx]
                r1 = adj_rev_1[idx]
                r2 = adj_rev_2[idx]
                if y > 0 and playable[idx - W]:
                    u = idx - W
                    nb4.append(u)
                    r1.append(u)
                if y + 1 < H and playable[idx + W]:
                    u = idx + W
                    nb4.append(u)
                    if height_above_floor[u] <= 8 or has_up_hook[u]:
                        r1.append(u)
                    else:
                        r2.append(u)
                if x > 0 and playable[idx - 1]:
                    u = idx - 1
                    nb4.append(u)
                    r1.append(u)
                if x + 1 < W and playable[idx + 1]:
                    u = idx + 1
                    nb4.append(u)
                    r1.append(u)
        self.adj_rev_1 = adj_rev_1
        self.adj_rev_2 = adj_rev_2
        self.adj_4 = adj_4

        ray_wall_pos = [None] * self.size
        ray_wall_neg = [None] * self.size
        z8 = [0.0] * 8
        for y in range(H):
            row_off = y * W
            for x in range(W):
                idx = row_off + x
                if gf[idx] != 0:
                    ray_wall_pos[idx] = z8
                    ray_wall_neg[idx] = z8
                    continue
                vp = [1.0] * 8
                for d_idx in range(8):
                    dx, dy = RAY8_DX[d_idx], RAY8_DY[d_idx]
                    step_len = 1.4142135 if (dx != 0 and dy != 0) else 1.0
                    cx_i, cy_i = x, y
                    dist = 12.0
                    for step in range(1, 13):
                        cx_i += dx
                        cy_i += dy
                        if cx_i < 0 or cx_i >= W or cy_i < 0 or cy_i >= H or gf[cy_i * W + cx_i] != 0:
                            dist = step * step_len
                            break
                    vp[d_idx] = min(1.0, dist / 12.0)
                ray_wall_pos[idx] = vp
                ray_wall_neg[idx] = [vp[RAY8_FLIP[i]] for i in range(8)]
        self.ray_wall_pos = ray_wall_pos
        self.ray_wall_neg = ray_wall_neg

        deadly_below = [0.0] * self.size
        deadly_left = [0.0] * self.size
        deadly_right = [0.0] * self.size
        floor_gap_left = [0.0] * self.size
        floor_gap_right = [0.0] * self.size
        for y in range(H):
            row_off = y * W
            for x in range(W):
                idx = row_off + x
                if gf[idx] != 0:
                    continue
                for dy in range(1, 17):
                    ny = y + dy
                    if ny >= H:
                        break
                    cell = gf[ny * W + x]
                    if cell == 3:
                        deadly_below[idx] = 1.0 / (dy + 0.5)
                        break
                    if cell != 0:
                        break
                for side, arr in ((-1, deadly_left), (1, deadly_right)):
                    mx = 0.0
                    for sx in (1, 2, 3):
                        nx = x + side * sx
                        if 0 <= nx < W:
                            for dy in range(0, 12):
                                ny = y + dy
                                if ny >= H:
                                    break
                                c = gf[ny * W + nx]
                                if c == 3:
                                    v = 1.0 / (sx + dy + 0.5)
                                    if v > mx:
                                        mx = v
                                    break
                                if c != 0:
                                    break
                    arr[idx] = mx
                if x > 0 and y + 1 < H and gf[idx - 1] == 0 and gf[idx + W - 1] == 0:
                    floor_gap_left[idx] = 1.0
                if x + 1 < W and y + 1 < H and gf[idx + 1] == 0 and gf[idx + W + 1] == 0:
                    floor_gap_right[idx] = 1.0

        self.deadly_below = deadly_below
        self.deadly_left = deadly_left
        self.deadly_right = deadly_right
        self.floor_gap_left = floor_gap_left
        self.floor_gap_right = floor_gap_right

        self._bfs_cache = {}
        self.pickup_bfs = {}
        self.pickup_spawns = []
        for p in info["pickups"]:
            px = max(0, min(W - 1, int(p["x"] // 32)))
            py = max(0, min(H - 1, int(p["y"] // 32)))
            key = (px, py)
            if key not in self.pickup_bfs:
                self.pickup_bfs[key] = self._compute_dist(py * W + px)
            self.pickup_spawns.append((px, py, p["x"], p["y"], p["kind"]))

    def wall_within(self, mx, my, ux, uy, max_d=120.0):
        W, H, gf = self.W, self.H, self.gf
        for d in (28.0, 56.0, 84.0, max_d):
            tx = int((mx + ux * d) // 32)
            ty = int((my + uy * d) // 32)
            if tx < 0 or tx >= W or ty < 0 or ty >= H or gf[ty * W + tx] != 0:
                return 1.0
        return 0.0

    def _compute_dist(self, start_idx):
        start_idx = self.nearest_air[start_idx]
        dist = [9999] * self.size
        dist[start_idx] = 0
        b0, b1, b2 = deque([start_idx]), deque(), deque()
        buckets = (b0, b1, b2)
        adj1 = self.adj_rev_1
        adj2 = self.adj_rev_2
        cur_d = 0
        rem = 1
        while rem > 0:
            q = buckets[cur_d % 3]
            while not q:
                cur_d += 1
                q = buckets[cur_d % 3]
            u = q.popleft()
            rem -= 1
            if dist[u] < cur_d:
                continue
            nd1 = cur_d + 1
            q1 = buckets[nd1 % 3]
            for v in adj1[u]:
                if nd1 < dist[v]:
                    dist[v] = nd1
                    q1.append(v)
                    rem += 1
            r2 = adj2[u]
            if r2:
                nd2 = cur_d + 2
                q2 = buckets[nd2 % 3]
                for v in r2:
                    if nd2 < dist[v]:
                        dist[v] = nd2
                        q2.append(v)
                        rem += 1
        return dist

    def get_bfs_coarse(self, tx, ty):
        key = (tx >> 1, ty >> 1)
        d = self._bfs_cache.get(key)
        if d is None:
            gx = min(self.W - 1, (key[0] << 1) + 1)
            gy = min(self.H - 1, (key[1] << 1) + 1)
            c_idx = gy * self.W + gx
            start = c_idx if self.playable[c_idx] else self.nearest_air[ty * self.W + tx]
            d = self._compute_dist(start)
            self._bfs_cache[key] = d
        return d

    def get_pickup_bfs(self, tx, ty):
        key = (tx, ty)
        d = self.pickup_bfs.get(key)
        if d is None:
            d = self._compute_dist(ty * self.W + tx)
            self.pickup_bfs[key] = d
        return d

    def way_dir(self, idx, dist):
        cur_d = dist[idx]
        if cur_d >= 9999 or cur_d == 0:
            return 0.0, 0.0, cur_d
        W = self.W
        adj = self.adj_4
        gf = self.gf
        cx, cy = idx % W, idx // W
        u = idx
        best_x, best_y = cx, cy
        for _ in range(5):
            best_v = u
            best_d = dist[u]
            for v in adj[u]:
                dv = dist[v]
                if dv < best_d:
                    best_d = dv
                    best_v = v
            if best_v == u:
                break
            vx, vy = best_v % W, best_v // W
            mx, my = (cx + vx) >> 1, (cy + vy) >> 1
            if gf[my * W + mx] != 0:
                break
            u = best_v
            best_x, best_y = vx, vy
        dx = float(best_x - cx)
        dy = float(best_y - cy)
        n = math.hypot(dx, dy)
        if n < 1e-6:
            return 0.0, 0.0, cur_d
        return dx / n, dy / n, cur_d

    def best_hook_for_dist(self, idx, dist, cur_d):
        best_ck = 0.0
        best_sk = 0.0
        best_gain = 1
        for b, ck, sk in self.hook_valid[idx]:
            g = cur_d - dist[b]
            if g > best_gain:
                best_gain = g
                best_ck = ck
                best_sk = sk
        if best_gain <= 1:
            return 0.0, 0.0, 0.0
        return best_ck, best_sk, min(1.0, (best_gain - 1) / 10.0)


def _get_map(info):
    key = (info["map_name"], len(info["map"]), len(info["map"][0]))
    md = _MAP_CACHE.get(key)
    if md is None:
        md = _MapData(info)
        _MAP_CACHE[key] = md
    return md


def _ortho(rng, shape, gain=1.0):
    rows, cols = shape
    a = rng.standard_normal((rows, cols))
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return (gain * q[:rows, :cols]).astype(np.float32)


def init_params():
    rng = np.random.default_rng(42)
    g = math.sqrt(2.0)
    return {
        "a_w1": _ortho(rng, (OBS_DIM, HID1), g),
        "a_b1": np.zeros(HID1, dtype=np.float32),
        "a_w2": _ortho(rng, (HID1, HID2), g),
        "a_b2": np.zeros(HID2, dtype=np.float32),
        "a_w3": _ortho(rng, (HID2, ACT_OUT), 0.01),
        "a_b3": np.zeros(ACT_OUT, dtype=np.float32),
        "c_w1": _ortho(rng, (OBS_DIM, HID1), g),
        "c_b1": np.zeros(HID1, dtype=np.float32),
        "c_w2": _ortho(rng, (HID1, HID2), g),
        "c_b2": np.zeros(HID2, dtype=np.float32),
        "c_w3": _ortho(rng, (HID2, 1), 1.0),
        "c_b3": np.zeros(1, dtype=np.float32),
    }


def _copy_params(p):
    return {k: v.copy() for k, v in p.items()}


def _sample_cat(logits, start, n, u, inv_temp=1.0):
    m = float(logits[start]) * inv_temp
    for i in range(1, n):
        v = float(logits[start + i]) * inv_temp
        if v > m:
            m = v
    s = 0.0
    exps = [0.0] * n
    for i in range(n):
        e = math.exp(float(logits[start + i]) * inv_temp - m)
        exps[i] = e
        s += e
    acc = 0.0
    thresh = u * s
    chosen = n - 1
    for i in range(n):
        acc += exps[i]
        if thresh <= acc:
            chosen = i
            break
    return chosen, math.log(max(exps[chosen] / s, 1e-12))


def _sample_masked_cat(logits, start, mask, u, inv_temp=1.0):
    m = -1e9
    for i in range(5):
        if mask[i]:
            v = float(logits[start + i]) * inv_temp
            if v > m:
                m = v
    s = 0.0
    exps = [0.0, 0.0, 0.0, 0.0, 0.0]
    for i in range(5):
        if mask[i]:
            e = math.exp(float(logits[start + i]) * inv_temp - m)
            exps[i] = e
            s += e
    acc = 0.0
    thresh = u * s
    chosen = 0
    for i in range(5):
        if mask[i]:
            acc += exps[i]
            if thresh <= acc:
                chosen = i
                break
            chosen = i
    return chosen, math.log(max(exps[chosen] / s, 1e-12))


class Bot:
    def __init__(self, info, params, deterministic=True, rng=None):
        self.info = info
        self.my_id = info["id"]
        self.md = _get_map(info)
        self.params = params
        self.deterministic = deterministic
        if rng is not None:
            self.rng = rng
        else:
            seed = (sum(ord(c) for c in info["map_name"]) * 997 + info["id"] * 31) & 0xFFFFFFFF
            self.rng = np.random.default_rng(seed)

        self.a_w1 = params["a_w1"]
        self.a_b1 = params["a_b1"]
        self.a_w2 = params["a_w2"]
        self.a_b2 = params["a_b2"]
        self.a_w3 = params["a_w3"]
        self.a_b3 = params["a_b3"]

        self.prev_jumped = False
        self.ammo = [0, -1, 10, 0, 0, 0]
        self.prev_weapons = {1, 2}
        self.prev_pickups_near = {}
        self.prev_x = None
        self.prev_y = None
        self.pos_hist = deque(maxlen=24)
        self.last_flip = 1.0
        self.stuck_turns = 0
        self.eval_no_prog = 0
        self.eval_best_d = 9999
        self.eval_goal_key = None
        self.eval_escape = 0
        self.last_moved = 10.0
        self.last_bfs_goal = None
        self.last_bfs_wpn = None
        self.last_bfs_hp = None
        self.last_foe_clear = False
        self.last_weapon = 2
        self.last_ready = True
        self.last_can_fire = True

        n_sp = len(self.md.pickup_spawns)
        self.visited_turn = [-1000] * n_sp
        self.explore_idx = -1
        self.explore_stuck = 0
        self.explore_best_d = 9999

    def _reset_life(self):
        self.prev_jumped = False
        self.ammo = [0, -1, 10, 0, 0, 0]
        self.prev_weapons = {1, 2}
        self.prev_pickups_near = {}
        self.prev_x = None
        self.prev_y = None
        self.pos_hist.clear()
        self.stuck_turns = 0
        self.eval_no_prog = 0
        self.eval_best_d = 9999
        self.eval_goal_key = None
        self.eval_escape = 0
        self.last_moved = 10.0
        self.last_bfs_goal = None
        self.last_bfs_wpn = None
        self.last_bfs_hp = None
        self.last_foe_clear = False
        self.last_weapon = 2
        self.last_ready = True
        self.last_can_fire = True
        self.explore_idx = -1
        self.explore_stuck = 0
        self.explore_best_d = 9999

    def _pick_explore_goal(self, cur_idx, turn):
        spawns = self.md.pickup_spawns
        n_sp = len(spawns)
        if n_sp == 0:
            return None
        best_i = self.explore_idx
        if 0 <= best_i < n_sp:
            px, py = spawns[best_i][0], spawns[best_i][1]
            d = self.md.get_pickup_bfs(px, py)[cur_idx]
            if d <= 4:
                self.visited_turn[best_i] = turn
                best_i = -1
            else:
                if d < self.explore_best_d:
                    self.explore_best_d = d
                    self.explore_stuck = 0
                else:
                    self.explore_stuck += 1
                    if self.explore_stuck >= 20:
                        self.visited_turn[best_i] = turn
                        best_i = -1
        if best_i < 0:
            best_score = 1e9
            for i in range(n_sp):
                px, py = spawns[i][0], spawns[i][1]
                d = self.md.get_pickup_bfs(px, py)[cur_idx]
                if d <= 4:
                    self.visited_turn[i] = turn
                    continue
                if d >= 9000:
                    continue
                sc = self.visited_turn[i] * 10 - min(d, 40)
                if sc < best_score:
                    best_score = sc
                    best_i = i
            self.explore_idx = best_i
            self.explore_stuck = 0
            self.explore_best_d = 9999
        if best_i < 0:
            return None
        px, py = spawns[best_i][0], spawns[best_i][1]
        return self.md.get_pickup_bfs(px, py)

    def extract_obs_and_anchors(self, view):
        me = view["me"]
        md = self.md
        W, H = md.W, md.H
        mx, my = me["x"], me["y"]
        mvx, mvy = me["vx"], me["vy"]
        tx = max(0, min(W - 1, int(mx // 32)))
        ty = max(0, min(H - 1, int(my // 32)))
        cur_idx = md.nearest_air[ty * W + tx]

        if self.prev_x is not None:
            moved = math.hypot(mx - self.prev_x, my - self.prev_y)
            self.last_moved = moved
        else:
            moved = 10.0
            self.last_moved = 10.0
        self.prev_x = mx
        self.prev_y = my

        oscillating = False
        if len(self.pos_hist) == 24:
            min_x = max_x = mx
            min_y = max_y = my
            for px_h, py_h in self.pos_hist:
                if px_h < min_x:
                    min_x = px_h
                elif px_h > max_x:
                    max_x = px_h
                if py_h < min_y:
                    min_y = py_h
                elif py_h > max_y:
                    max_y = py_h
            if (max_x - min_x) < 180.0 and (max_y - min_y) < 220.0:
                oscillating = True
        self.pos_hist.append((mx, my))

        if moved < 5.0 or oscillating:
            self.stuck_turns = min(20, self.stuck_turns + 1)
        else:
            self.stuck_turns = 0

        cur_w = me["weapon"]
        self.last_weapon = cur_w
        owned = me["weapons"]
        for w in owned:
            if w not in self.prev_weapons:
                self.ammo[w] = 10
        self.prev_weapons = set(owned)
        self.ammo[cur_w] = me["ammo"]
        ticks_to_reload = max(0, WEAPON_RELOAD[cur_w] - me["since_shot"])
        can_fire = bool(ticks_to_reload <= 4)
        ready = bool(can_fire and me["ammo"] != 0)
        self.last_can_fire = can_fire
        self.last_ready = ready

        others = view["others"]
        foe = None
        foe2 = None
        n_clear = 0
        foe_dist = 1000.0
        if others:
            best_sc = 1e9
            sec_sc = 1e9
            for o in others:
                d = math.hypot(o["x"] - mx, o["y"] - my)
                if o["clear"]:
                    n_clear += 1
                    sc = d * 0.55
                else:
                    sc = d
                if sc < best_sc:
                    foe2 = foe
                    sec_sc = best_sc
                    foe = o
                    foe_dist = d
                    best_sc = sc
                elif sc < sec_sc:
                    foe2 = o
                    sec_sc = sc

        if foe is not None:
            ftx = max(0, min(W - 1, int(foe["x"] // 32)))
            fty = max(0, min(H - 1, int(foe["y"] // 32)))
            goal_key = (ftx >> 2, fty >> 2)
            goal_bfs = md.get_bfs_coarse(ftx, fty)
            way_foe_x, way_foe_y, bfs_goal_d = md.way_dir(cur_idx, goal_bfs)
            h_foe_x, h_foe_y, h_foe_g = md.best_hook_for_dist(cur_idx, goal_bfs, bfs_goal_d)
            self.explore_idx = -1
        else:
            exp_bfs = self._pick_explore_goal(cur_idx, view["turn"])
            goal_key = ("exp", self.explore_idx)
            if exp_bfs is not None:
                way_foe_x, way_foe_y, bfs_goal_d = md.way_dir(cur_idx, exp_bfs)
                h_foe_x, h_foe_y, h_foe_g = md.best_hook_for_dist(cur_idx, exp_bfs, bfs_goal_d)
            else:
                way_foe_x = way_foe_y = 0.0
                bfs_goal_d = 40
                h_foe_x = h_foe_y = h_foe_g = 0.0

        foe_clear = bool(foe is not None and foe["clear"])
        self.last_bfs_goal = bfs_goal_d if bfs_goal_d < 9000 else None
        self.last_foe_clear = foe_clear

        if self.deterministic:
            if foe_clear or goal_key != self.eval_goal_key or bfs_goal_d >= 9000:
                self.eval_goal_key = goal_key
                self.eval_best_d = bfs_goal_d if bfs_goal_d < 9000 else 9999
                self.eval_no_prog = 0
                self.eval_escape = 0
            elif bfs_goal_d < self.eval_best_d - 1:
                self.eval_best_d = bfs_goal_d
                self.eval_no_prog = 0
                self.eval_escape = 0
            else:
                self.eval_no_prog += 1
                if self.eval_no_prog >= 30:
                    self.eval_escape = 10
                    self.eval_no_prog = 16

        my_hp = me["health"]
        my_arm = me["armor"]
        ehp = my_hp + my_arm
        best_wpn_kind = None
        best_wpn_eff = 9999
        best_wpn_bfs = None
        best_wpn_d = 60
        best_hp_eff = 9999
        best_hp_d = 60
        best_hp_bfs = None
        cur_near = {}
        for p in view["pickups"]:
            kind = p["kind"]
            px_f, py_f = p["x"], p["y"]
            px = max(0, min(W - 1, int(px_f // 32)))
            py = max(0, min(H - 1, int(py_f // 32)))
            if kind in PICKUP_WPN_KIND:
                if abs(px_f - mx) < 105.0 and abs(py_f - my) < 105.0:
                    cur_near[(int(px_f), int(py_f))] = kind
                pbfs = md.get_pickup_bfs(px, py)
                pd = pbfs[cur_idx]
                w_id = PICKUP_WPN_KIND[kind]
                need = (w_id not in self.prev_weapons) or (self.ammo[w_id] <= 3)
                eff_d = pd if need else pd + 16
                if eff_d < best_wpn_eff:
                    best_wpn_eff = eff_d
                    best_wpn_d = pd
                    best_wpn_kind = kind
                    best_wpn_bfs = pbfs
            elif (kind == "health" and my_hp < 10) or (kind == "armor" and my_arm < 10):
                pbfs = md.get_pickup_bfs(px, py)
                pd = pbfs[cur_idx]
                eff_pd = pd if (kind == "health" and my_hp <= 6) else (pd + 4 if my_hp <= 6 else pd)
                if eff_pd < best_hp_eff:
                    best_hp_eff = eff_pd
                    best_hp_d = pd
                    best_hp_bfs = pbfs

        if self.prev_pickups_near:
            for pos, kind in self.prev_pickups_near.items():
                if pos not in cur_near:
                    w_id = PICKUP_WPN_KIND[kind]
                    if w_id in self.prev_weapons:
                        self.ammo[w_id] = 10
        self.prev_pickups_near = cur_near

        if best_wpn_bfs is not None:
            way_wpn_x, way_wpn_y, wpn_d = md.way_dir(cur_idx, best_wpn_bfs)
            wpn_val = PICKUP_WPN_VAL[best_wpn_kind]
            self.last_bfs_wpn = wpn_d if wpn_d < 9000 else None
        else:
            way_wpn_x = way_wpn_y = 0.0
            wpn_d = 60
            wpn_val = 0.0
            self.last_bfs_wpn = None

        if best_hp_bfs is not None:
            way_hp_x, way_hp_y, hp_d = md.way_dir(cur_idx, best_hp_bfs)
            self.last_bfs_hp = hp_d if hp_d < 9000 else None
        else:
            way_hp_x = way_hp_y = 0.0
            hp_d = 60
            self.last_bfs_hp = None

        if best_hp_bfs is not None and my_hp <= 6:
            h_pick_x, h_pick_y, h_pick_g = md.best_hook_for_dist(cur_idx, best_hp_bfs, hp_d)
        elif best_wpn_bfs is not None and (best_hp_bfs is None or (len(self.prev_weapons) <= 2) or best_wpn_d <= best_hp_d + 4):
            h_pick_x, h_pick_y, h_pick_g = md.best_hook_for_dist(cur_idx, best_wpn_bfs, wpn_d)
        elif best_hp_bfs is not None:
            h_pick_x, h_pick_y, h_pick_g = md.best_hook_for_dist(cur_idx, best_hp_bfs, hp_d)
        else:
            h_pick_x = h_pick_y = h_pick_g = 0.0

        if foe_clear and abs(foe["x"] - mx) > 6.0:
            flip = 1.0 if (foe["x"] >= mx) else -1.0
        elif abs(way_foe_x) > 0.05:
            flip = 1.0 if way_foe_x >= 0.0 else -1.0
        elif foe is not None and abs(foe["x"] - mx) > 6.0:
            flip = 1.0 if (foe["x"] >= mx) else -1.0
        else:
            flip = self.last_flip
        self.last_flip = flip

        up_pair = md.hook_up_r[cur_idx] if flip >= 0.0 else md.hook_up_l[cur_idx]
        if up_pair is not None:
            h_up_x, h_up_y = up_pair
            h_up_avail = 1.0
        else:
            h_up_x, h_up_y = 0.0, -1.0
            h_up_avail = 0.0

        if foe is not None:
            dx = foe["x"] - mx
            dy = foe["y"] - my
            dist = max(1.0, foe_dist)
            u0x, u0y = dx / dist, dy / dist

            fvx, fvy = foe["vx"], foe["vy"]
            t_fire = float(min(4, ticks_to_reload))
            v_proj = WEAPON_SPEED[cur_w]
            dx_f = dx - mvx * t_fire
            dy_f = dy - mvy * t_fire

            if cur_w == 4:
                t1 = t_fire + min(38.0, dist / 20.0)
                p1x = dx_f + fvx * t1
                p1y = dy_f + fvy * t1 + (min(120.0, 0.25 * t1 * t1) if not foe["grounded"] else 0.0)
                d1 = math.hypot(p1x, p1y)
                t1 = t_fire + min(38.0, d1 / 20.0)
                p1x = dx_f + fvx * t1
                p1y = dy_f + fvy * t1 + (min(120.0, 0.25 * t1 * t1) if not foe["grounded"] else 0.0)
                d1 = math.hypot(p1x, p1y)
                drop = 0.0007 * d1 * d1
                p1y_arc = p1y - drop
                n1 = max(1.0, math.hypot(p1x, p1y_arc))
                u1x, u1y = p1x / n1, p1y_arc / n1

                p2x = dx_f + 0.5 * fvx * t1
                p2y = dy_f + 0.5 * fvy * t1 - 0.0007 * (p2x * p2x + dy_f * dy_f)
                n2 = max(1.0, math.hypot(p2x, p2y))
                u2x, u2y = p2x / n2, p2y / n2

                p3y_arc = p1y + 24.0 - drop
                n3 = max(1.0, math.hypot(p1x, p3y_arc))
                u3x, u3y = p1x / n3, p3y_arc / n3
            else:
                t1 = t_fire if v_proj > 1000.0 else (t_fire + min(30.0, dist / v_proj))
                grav_term = min(120.0, 0.25 * t1 * t1) if not foe["grounded"] else 0.0
                p1x = dx_f + fvx * t1
                p1y = dy_f + fvy * t1 + grav_term
                n1 = max(1.0, math.hypot(p1x, p1y))
                u1x, u1y = p1x / n1, p1y / n1

                p2x = dx_f + 0.5 * fvx * t1
                p2y = dy_f + 0.5 * fvy * t1 + 0.5 * grav_term
                n2 = max(1.0, math.hypot(p2x, p2y))
                u2x, u2y = p2x / n2, p2y / n2

                p3x = p1x
                p3y = p1y + 20.0
                n3 = max(1.0, math.hypot(p3x, p3y))
                u3x, u3y = p3x / n3, p3y / n3

            wall_close_direct = md.wall_within(mx, my, u0x, u0y, 120.0)
            wall_close_arc = md.wall_within(mx, my, u1x, u1y, 120.0)
            fw = foe["weapon"]
            foe_ready = 1.0 if (1 <= fw <= 5 and foe["since_shot"] >= WEAPON_RELOAD[fw]) else 0.0
        else:
            if abs(way_foe_x) + abs(way_foe_y) > 0.01:
                u0x = u1x = u2x = u3x = way_foe_x
                u0y = u1y = u2y = u3y = way_foe_y
            else:
                u0x = u1x = u2x = u3x = flip
                u0y = u1y = u2y = u3y = 0.0
            wall_close_direct = 1.0
            wall_close_arc = 1.0
            foe_ready = 0.0

        combat_anchors = ((u0x, u0y), (u1x, u1y), (u2x, u2y), (u3x, u3y))
        hook_anchors = (
            (u0x, u0y),
            (h_foe_x, h_foe_y),
            (h_pick_x, h_pick_y),
            (h_up_x, h_up_y),
        )

        threat_present = 0.0
        th_dx = th_dy = th_vx = th_vy = th_gren = th_time = 0.0
        best_th_t = 999.0
        for s in view["shots"]:
            sdx = s["x"] - mx
            sdy = s["y"] - my
            svx = s["vx"]
            svy = s["vy"]
            closing = -(sdx * svx + sdy * svy)
            if closing <= 0.0:
                continue
            v2 = svx * svx + svy * svy + 1e-6
            t_cpa = closing / v2
            if t_cpa > 25.0:
                continue
            miss = math.hypot(sdx + svx * t_cpa, sdy + svy * t_cpa)
            thresh = 140.0 if s["weapon"] == 4 else 55.0
            if miss < thresh and t_cpa < best_th_t:
                best_th_t = t_cpa
                threat_present = 1.0
                th_dx = max(-2.0, min(2.0, sdx * flip / 300.0))
                th_dy = max(-2.0, min(2.0, sdy / 300.0))
                th_vx = max(-2.0, min(2.0, svx * flip / 50.0))
                th_vy = max(-2.0, min(2.0, svy / 50.0))
                th_gren = 1.0 if s["weapon"] == 4 else 0.0
                th_time = max(0.0, 1.0 - t_cpa * 0.04)

        hstate = me["hook"]
        hook_idle = hstate == ""
        hdx = hdy = hdist = h_align = 0.0
        if not hook_idle:
            rhx = me["hook_x"] - mx
            rhy = me["hook_y"] - my
            hdx = max(-1.5, min(1.5, rhx * flip / 380.0))
            hdy = max(-1.5, min(1.5, rhy / 380.0))
            hdist = min(1.5, math.hypot(hdx, hdy))
            hn = math.hypot(rhx, rhy)
            if hn > 1.0:
                h_align = (rhx * way_foe_x + rhy * way_foe_y) / hn

        wmask = [False, False, False, False, False]
        w_oh = [0.0, 0.0, 0.0, 0.0, 0.0]
        w_oh[cur_w - 1] = 1.0
        w_am = [0.0, 0.0, 0.0, 0.0, 0.0]
        has_power_wpn = 0.0
        for w in owned:
            a = self.ammo[w]
            if w <= 2 or a != 0:
                wmask[w - 1] = True
                if w >= 3:
                    has_power_wpn = 1.0
            w_am[w - 1] = 1.0 if a < 0 else a * 0.1
        if not any(wmask):
            wmask[1] = True

        if hook_idle:
            hmask = (
                True,
                bool(foe_clear and foe_dist < 410.0),
                bool(h_foe_g > 0.0),
                bool(h_pick_g > 0.0),
                bool(h_up_avail > 0.0),
            )
        else:
            hmask = _HMASK_ACTIVE

        if foe is not None:
            dx_c = (foe["x"] - mx) * flip
            dy = foe["y"] - my
            dist = max(1.0, foe_dist)
            f_aim = foe["aim"]
            fw = foe["weapon"]
            foe_feats = [
                1.0,
                1.0 if foe_clear else 0.0,
                max(-2.0, min(2.0, dx_c * 0.002)),
                max(-2.0, min(2.0, dy * 0.002)),
                dx_c / dist,
                dy / dist,
                min(1.5, dist * 0.00125),
                math.exp(-dist * 0.005),
                1.0 if dist < 68.0 else 0.0,
                1.0 if dist < 145.0 else 0.0,
                max(-2.0, min(2.0, foe["vx"] * flip * 0.1)),
                max(-2.0, min(2.0, foe["vy"] / 15.0)),
                1.0 if foe["grounded"] else 0.0,
                1.0 if foe["hook"] == "attached" else 0.0,
                1.0 if foe["hooked"] == self.my_id else 0.0,
                math.cos(f_aim) * (mx - foe["x"]) / dist + math.sin(f_aim) * (my - foe["y"]) / dist,
                1.0 if fw == 3 else 0.0,
                1.0 if fw == 4 else 0.0,
                1.0 if fw == 5 else 0.0,
                min(1.0, foe["since_shot"] * 0.025),
            ]
        else:
            foe_feats = [0.0] * 20

        if foe2 is not None:
            f2x = max(-2.0, min(2.0, (foe2["x"] - mx) * flip * 0.002))
            f2y = max(-2.0, min(2.0, (foe2["y"] - my) * 0.002))
        else:
            f2x = f2y = 0.0

        if flip > 0.0:
            rays = md.ray_wall_pos[cur_idx]
            d_ahead = md.deadly_right[cur_idx]
            d_behind = md.deadly_left[cur_idx]
            gap_ahead = md.floor_gap_right[cur_idx]
        else:
            rays = md.ray_wall_neg[cur_idx]
            d_ahead = md.deadly_left[cur_idx]
            d_behind = md.deadly_right[cur_idx]
            gap_ahead = md.floor_gap_left[cur_idx]

        scores = view["scores"]
        my_sc = scores[self.my_id]["score"]
        best_rival = max((s["score"] for i, s in enumerate(scores) if i != self.my_id), default=0)

        wpn_align = way_wpn_x * way_foe_x + way_wpn_y * way_foe_y
        hp_align = way_hp_x * way_foe_x + way_hp_y * way_foe_y
        gren_self_danger = 1.0 if (cur_w == 4 and (foe_dist < 155.0 or wall_close_arc > 0.5)) else 0.0
        need_hp_now = 1.0 if (my_hp <= 6 and best_hp_bfs is not None and hp_d < 18) else 0.0
        need_arm_now = 1.0 if (ehp < 13 and best_hp_bfs is not None and hp_d < 10) else 0.0

        lst = [
            # 0..15: Self state (16)
            max(-2.0, min(2.0, mvx * flip * 0.1)),
            max(-2.0, min(2.0, mvy / 15.0)),
            1.0 if me["grounded"] else 0.0,
            1.0 if me["air_jump"] else 0.0,
            1.0 if self.prev_jumped else 0.0,
            my_hp * 0.1,
            my_arm * 0.1,
            ehp * 0.05,
            1.0 if hstate == "flying" else 0.0,
            1.0 if hstate == "attached" else 0.0,
            1.0 if me["hooked"] != -1 else 0.0,
            hdx,
            hdy,
            hdist,
            min(1.0, me["since_shot"] * 0.025),
            1.0 if me["ammo"] < 0 else me["ammo"] * 0.1,
            # 16..25: Weapons (10)
            *w_oh,
            *w_am,
            # 26..45: Primary enemy (20)
            *foe_feats,
            # 46..49: Multi-enemy (4)
            min(1.5, len(others) * 0.25),
            min(1.5, n_clear / 3.0),
            f2x,
            f2y,
            # 50..67: Navigation & Hook anchors (18)
            way_foe_x * flip,
            way_foe_y,
            min(1.5, bfs_goal_d * 0.025),
            1.0 if best_wpn_bfs is not None else 0.0,
            way_wpn_x * flip,
            way_wpn_y,
            min(1.5, wpn_d * 0.025),
            wpn_val,
            1.0 if best_hp_bfs is not None else 0.0,
            way_hp_x * flip,
            way_hp_y,
            min(1.5, hp_d * 0.025),
            h_foe_x * flip,
            h_foe_y,
            h_foe_g,
            h_pick_x * flip,
            h_pick_y,
            h_pick_g,
            # 68..79: Terrain & Hazards (12)
            *rays,
            md.deadly_below[cur_idx],
            d_ahead,
            d_behind,
            gap_ahead,
            # 80..85: Incoming threat (6)
            threat_present,
            th_dx,
            th_dy,
            th_vx,
            th_vy,
            th_gren,
            # 86..103: Extra tactical context (18)
            h_up_avail,
            max(-1.0, min(1.0, (my_sc - best_rival) * 0.1)),
            1.0 if ready else 0.0,
            1.0 if (foe_clear and foe_dist < 370.0) else 0.0,
            h_align,
            1.0 - has_power_wpn,
            wall_close_direct,
            wall_close_arc,
            min(1.0, self.stuck_turns * 0.125),
            1.0 if (foe_clear and foe_dist < 800.0) else 0.0,
            th_time,
            foe_ready,
            wpn_align,
            hp_align,
            gren_self_danger,
            need_hp_now,
            need_arm_now,
            min(1.0, view["turn"] / 600.0),
        ]
        obs = np.array(lst, dtype=np.float32)
        return obs, wmask, hmask, combat_anchors, hook_anchors, flip, hook_idle

    def _actor_forward(self, obs):
        h1 = np.tanh(obs @ self.a_w1 + self.a_b1)
        h2 = np.tanh(h1 @ self.a_w2 + self.a_b2)
        return h2 @ self.a_w3 + self.a_b3

    def _decode_action(self, move_idx, jump_idx, fire_idx, wpn_idx, caim_idx, hact_idx, combat_anchors, hook_anchors, flip, hook_idle):
        move = int(round((move_idx - 1) * flip))
        jump_out = 1 if (jump_idx == 1 and not self.prev_jumped) else 0
        self.prev_jumped = bool(jump_out)

        hook_out = 1 if hact_idx > 0 else 0
        starting_wall_hook = hook_out == 1 and hook_idle and hact_idx >= 2
        if hook_out == 1 and hook_idle:
            ux, uy = hook_anchors[hact_idx - 1]
        else:
            ux, uy = combat_anchors[caim_idx]

        fire_out = 0 if starting_wall_hook else fire_idx

        return {
            "move": move,
            "jump": jump_out,
            "fire": fire_out,
            "hook": hook_out,
            "weapon": wpn_idx + 1,
            "aim_x": ux * 200.0,
            "aim_y": uy * 200.0,
        }

    def tick(self, view):
        if view["me"] is None:
            self._reset_life()
            return None
        obs, wmask, hmask, c_anch, h_anch, flip, hook_idle = self.extract_obs_and_anchors(view)
        out = self._actor_forward(obs)

        if self.deterministic:
            u = self.rng.random(3)
            if self.eval_escape > 0 and not self.last_foe_clear:
                self.eval_escape -= 1
                inv_t = 0.25
            elif self.stuck_turns >= 6 and not self.last_foe_clear:
                inv_t = 0.55
            elif self.stuck_turns >= 3 and not self.last_foe_clear:
                inv_t = 1.2
            else:
                inv_t = 4.0
            move_idx, _ = _sample_cat(out, 0, N_MOVE, float(u[0]), inv_t)
            jump_idx, _ = _sample_cat(out, 3, N_JUMP, float(u[1]), inv_t)
            fire_idx = 0 if out[5] >= out[6] else 1
            best_w, best_wv = 1, -1e18
            for i in range(5):
                if wmask[i] and out[7 + i] > best_wv:
                    best_wv = float(out[7 + i])
                    best_w = i
            wpn_idx = best_w
            caim_idx = int(np.argmax(out[12:16]))
            hact_idx, _ = _sample_masked_cat(out, 16, hmask, float(u[2]), inv_t)
        else:
            u = self.rng.random(6)
            move_idx, _ = _sample_cat(out, 0, N_MOVE, float(u[0]))
            jump_idx, _ = _sample_cat(out, 3, N_JUMP, float(u[1]))
            fire_idx, _ = _sample_cat(out, 5, N_FIRE, float(u[2]))
            wpn_idx, _ = _sample_masked_cat(out, 7, wmask, float(u[3]))
            caim_idx, _ = _sample_cat(out, 12, N_CAIM, float(u[4]))
            hact_idx, _ = _sample_masked_cat(out, 16, hmask, float(u[5]))

        return self._decode_action(move_idx, jump_idx, fire_idx, wpn_idx, caim_idx, hact_idx, c_anch, h_anch, flip, hook_idle)

    def tick_train(self, view):
        if view["me"] is None:
            self._reset_life()
            return None, None
        obs, wmask, hmask, c_anch, h_anch, flip, hook_idle = self.extract_obs_and_anchors(view)
        out = self._actor_forward(obs)

        ch1 = np.tanh(obs @ self.params["c_w1"] + self.params["c_b1"])
        ch2 = np.tanh(ch1 @ self.params["c_w2"] + self.params["c_b2"])
        val = float((ch2 @ self.params["c_w3"] + self.params["c_b3"])[0])

        u = self.rng.random(6)
        move_idx, lp0 = _sample_cat(out, 0, N_MOVE, float(u[0]))
        jump_idx, lp1 = _sample_cat(out, 3, N_JUMP, float(u[1]))
        fire_idx, lp2 = _sample_cat(out, 5, N_FIRE, float(u[2]))
        wpn_idx, lp3 = _sample_masked_cat(out, 7, wmask, float(u[3]))
        caim_idx, lp4 = _sample_cat(out, 12, N_CAIM, float(u[4]))
        hact_idx, lp5 = _sample_masked_cat(out, 16, hmask, float(u[5]))

        starting_wall_hook = (hact_idx >= 2) and hook_idle
        fire_act = 1.0 if (self.last_can_fire and not starting_wall_hook) else 0.0
        # Weapon choice causally affects the shot fired: update only on active firing steps
        wpn_act = 1.0 if (fire_idx == 1 and self.last_can_fire and not starting_wall_hook) else 0.0
        caim_act = 1.0 if (fire_idx == 1 and self.last_can_fire and not (hact_idx > 0 and hook_idle)) else 0.0
        hact_act = 1.0 if (hmask[1] or hmask[2] or hmask[3] or hmask[4]) else 0.0
        hactive = (1.0, 1.0, fire_act, wpn_act, caim_act, hact_act)

        act_dict = self._decode_action(
            move_idx, jump_idx, fire_idx, wpn_idx, caim_idx, hact_idx, c_anch, h_anch, flip, hook_idle
        )
        trans = (
            obs,
            wmask,
            hmask,
            hactive,
            (move_idx, jump_idx, fire_idx, wpn_idx, caim_idx, hact_idx),
            (lp0, lp1, lp2, lp3, lp4, lp5),
            val,
        )
        return act_dict, trans


class _Adam:
    def __init__(self, params, keys):
        self.keys = keys
        self.m = {k: np.zeros_like(params[k], dtype=np.float32) for k in keys}
        self.v = {k: np.zeros_like(params[k], dtype=np.float32) for k in keys}
        self.t = 0

    def step(self, params, grads, lr, max_norm=0.5, eps=1e-5):
        self.t += 1
        sq_norm = 0.0
        for k in self.keys:
            g = grads[k]
            sq_norm += float(np.sum(g * g))
        norm = math.sqrt(sq_norm)
        scale = max_norm / norm if norm > max_norm else 1.0

        b1, b2 = 0.9, 0.999
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        step_size = lr * math.sqrt(bc2) / bc1
        for k in self.keys:
            g = grads[k] * scale
            m = self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            v = self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            params[k] -= step_size * m / (np.sqrt(v) + eps)


def _batch_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _batch_masked_softmax(z, mask):
    zm = np.where(mask, z, -1e9)
    zm = zm - zm.max(axis=1, keepdims=True)
    e = np.where(mask, np.exp(zm), 0.0)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _ppo_update(params, act_opt, crt_opt, buf, lr, ent_coef, rng, epochs=4, batch_size=128, clip_eps=0.2):
    obs = buf["obs"]
    wmask = buf["wmask"]
    hmask = buf["hmask"]
    hactive = buf["hactive"]
    disc = buf["disc"]
    old_logps = buf["logps"]
    adv = buf["adv"]
    ret = buf["ret"]

    N = obs.shape[0]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    head_slices = (
        (0, 3, 0, 0),
        (3, 5, 1, 0),
        (5, 7, 2, 0),
        (7, 12, 3, 1),
        (12, 16, 4, 0),
        (16, 21, 5, 2),
    )

    actor_done = False
    for _ in range(epochs):
        perm = rng.permutation(N)
        kl_sum = 0.0
        n_mb = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            B = idx.shape[0]
            if B < 16:
                continue
            x = obs[idx]
            rt = ret[idx]

            if not actor_done:
                wm = wmask[idx]
                hm = hmask[idx]
                ha = hactive[idx]
                da = disc[idx]
                olps = old_logps[idx]
                ad = adv[idx]
                ar = np.arange(B)

                ah1 = np.tanh(x @ params["a_w1"] + params["a_b1"])
                ah2 = np.tanh(ah1 @ params["a_w2"] + params["a_b2"])
                out = ah2 @ params["a_w3"] + params["a_b3"]

                dout = np.zeros_like(out, dtype=np.float32)
                mb_kl = 0.0
                active_heads = 0

                for s0, s1, col, mask_kind in head_slices:
                    act_w = ha[:, col]
                    denom = float(act_w.sum())
                    if denom < 4.0:
                        continue
                    logits = out[:, s0:s1]
                    if mask_kind == 1:
                        m = wm
                        p = _batch_masked_softmax(logits, m)
                        lp = np.where(m, np.log(np.maximum(p, 1e-12)), 0.0)
                    elif mask_kind == 2:
                        m = hm
                        p = _batch_masked_softmax(logits, m)
                        lp = np.where(m, np.log(np.maximum(p, 1e-12)), 0.0)
                    else:
                        m = None
                        p = _batch_softmax(logits)
                        lp = np.log(np.maximum(p, 1e-12))

                    ent = -np.sum(p * lp, axis=1)
                    new_lp_h = lp[ar, da[:, col]]
                    log_ratio = np.clip(new_lp_h - olps[:, col], -10.0, 10.0)
                    ratio = np.exp(log_ratio)
                    mb_kl += float(np.sum(((ratio - 1.0) - log_ratio) * act_w)) / denom
                    active_heads += 1

                    obj1 = ratio * ad
                    obj2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ad
                    dL_dlogp = (np.where(obj1 <= obj2, -ratio * ad, 0.0) * act_w).astype(np.float32) / denom

                    g_z = -dL_dlogp[:, None] * p
                    g_z[ar, da[:, col]] += dL_dlogp
                    g_ent = (float(ent_coef) / denom) * (act_w[:, None]) * p * (lp + ent[:, None])
                    if m is not None:
                        g_ent = np.where(m, g_ent, 0.0)
                    dout[:, s0:s1] = g_z + g_ent

                if active_heads > 0:
                    kl_sum += mb_kl / active_heads
                    n_mb += 1

                da_w3 = ah2.T @ dout
                da_b3 = dout.sum(axis=0)
                dah2 = dout @ params["a_w3"].T
                dz2 = dah2 * (1.0 - ah2 * ah2)
                da_w2 = ah1.T @ dz2
                da_b2 = dz2.sum(axis=0)
                dah1 = dz2 @ params["a_w2"].T
                dz1 = dah1 * (1.0 - ah1 * ah1)
                da_w1 = x.T @ dz1
                da_b1 = dz1.sum(axis=0)

                act_opt.step(
                    params,
                    {"a_w1": da_w1, "a_b1": da_b1, "a_w2": da_w2, "a_b2": da_b2, "a_w3": da_w3, "a_b3": da_b3},
                    lr=lr,
                    max_norm=0.5,
                )

            ch1 = np.tanh(x @ params["c_w1"] + params["c_b1"])
            ch2 = np.tanh(ch1 @ params["c_w2"] + params["c_b2"])
            vpred = (ch2 @ params["c_w3"] + params["c_b3"])[:, 0]
            dv = ((vpred - rt) / B).astype(np.float32)[:, None]

            dc_w3 = ch2.T @ dv
            dc_b3 = dv.sum(axis=0)
            dch2 = dv @ params["c_w3"].T
            dcz2 = dch2 * (1.0 - ch2 * ch2)
            dc_w2 = ch1.T @ dcz2
            dc_b2 = dcz2.sum(axis=0)
            dch1 = dcz2 @ params["c_w2"].T
            dcz1 = dch1 * (1.0 - ch1 * ch1)
            dc_w1 = x.T @ dcz1
            dc_b1 = dcz1.sum(axis=0)

            crt_opt.step(
                params,
                {"c_w1": dc_w1, "c_b1": dc_b1, "c_w2": dc_w2, "c_b2": dc_b2, "c_w3": dc_w3, "c_b3": dc_b3},
                lr=lr * 2.0,
                max_norm=0.5,
            )

        if not actor_done and n_mb > 0 and (kl_sum / n_mb) > 0.025:
            actor_done = True


def _sample_match_config(stage, rng, league):
    r = float(rng.random())
    if stage == 1:
        turns = 350
        if r < 0.45:
            return ["dummy"], turns
        if r < 0.90:
            return ["hunter"], turns
        return ["fighter"], turns
    elif stage == 2:
        turns = 450
        if r < 0.15:
            return ["dummy"], turns
        if r < 0.50:
            return ["hunter"], turns
        return ["fighter"], turns
    elif stage == 3:
        turns = 600
        if r < 0.08:
            return ["dummy"], turns
        if r < 0.14:
            return ["hunter"], turns
        if r < 0.78 or not league:
            return ["fighter"], turns
        snap = league[int(rng.integers(len(league)))]
        return [lambda info, p=snap: Bot(info, p, deterministic=True)], turns
    else:
        turns = 600
        if r < 0.08:
            return ["dummy"], turns
        if r < 0.13:
            return ["hunter"], turns
        if r < 0.72 or not league:
            return ["fighter"], turns
        snap = league[int(rng.integers(len(league)))]
        return [lambda info, p=snap: Bot(info, p, deterministic=True)], turns


def train(env, params):
    params = _copy_params(params)
    rng = np.random.default_rng(12345)

    act_keys = ("a_w1", "a_b1", "a_w2", "a_b2", "a_w3", "a_b3")
    crt_keys = ("c_w1", "c_b1", "c_w2", "c_b2", "c_w3", "c_b3")
    act_opt = _Adam(params, act_keys)
    crt_opt = _Adam(params, crt_keys)

    total_ticks_budget = max(1, int(env.ticks_left))
    total_secs_budget = max(1.0, float(env.seconds_left))
    gamma = 0.95
    gae_lam = 0.92

    league = []
    next_league_upd = 48
    recent_pts = {"dummy": deque(maxlen=20), "hunter": deque(maxlen=20), "fighter": deque(maxlen=30), "other": deque(maxlen=20)}
    recent_hits = deque(maxlen=20)
    recent_kd = deque(maxlen=20)
    recent_ev = deque(maxlen=20)
    update_idx = 0
    stage = 1
    stage_eps = 0
    best_comp = -1.0

    def get_stage(progress):
        nonlocal stage, stage_eps
        if stage == 1:
            d_ok = len(recent_pts["dummy"]) >= 8 and float(np.mean(recent_pts["dummy"])) >= 0.65
            if d_ok or progress >= 0.15:
                stage = 2
                stage_eps = 0
        elif stage == 2:
            h_ok = stage_eps >= 10 and len(recent_pts["hunter"]) >= 8 and float(np.mean(recent_pts["hunter"])) >= 0.58
            if h_ok or progress >= 0.35:
                stage = 3
                stage_eps = 0
        elif stage == 3:
            f_ok = stage_eps >= 25 and len(recent_pts["fighter"]) >= 16 and float(np.mean(recent_pts["fighter"])) >= 0.50
            if f_ok:
                stage = 4
                stage_eps = 0
        return stage

    def start_episode(progress):
        nonlocal stage_eps
        st = get_stage(progress)
        stage_eps += 1
        opps, turns = _sample_match_config(st, rng, league)
        tag = opps[0] if (len(opps) == 1 and isinstance(opps[0], str)) else "other"
        view = env.reset(opponents=opps, seed=int(rng.integers(1 << 30)), turns=turns)
        bot = Bot(env.info, params, deterministic=False, rng=rng)
        my_id = env.info["id"]
        sc = view["scores"][my_id]
        me = view["me"]
        return {
            "view": view,
            "bot": bot,
            "tag": tag,
            "my_id": my_id,
            "prev_kills": sc["kills"],
            "prev_deaths": sc["deaths"],
            "prev_score": sc["score"],
            "prev_hp": me["health"] if me else None,
            "prev_arm": me["armor"] if me else None,
            "prev_weapons": set(me["weapons"]) if me else {1, 2},
            "prev_pwr_ammo": 0,
            "prev_bfs_goal": None,
            "prev_bfs_wpn": None,
            "prev_bfs_hp": None,
        }

    ep = start_episode(0.0)
    env.save(params)

    while True:
        tick_prog = 1.0 - env.ticks_left / total_ticks_budget
        sec_prog = 1.0 - env.seconds_left / total_secs_budget
        progress = max(0.0, min(1.0, max(tick_prog, sec_prog)))

        rollout_len = 2048 if stage >= 3 else 1024
        batch_size = 256 if stage >= 3 else 128

        lr = 1.8e-3 * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        ent_coef = 0.015 * (1.0 - 0.88 * progress)

        obs_list = []
        wmask_list = []
        hmask_list = []
        hactive_list = []
        disc_list = []
        logps_list = []
        val_list = []
        rew_list = []
        done_list = []

        steps_collected = 0
        roll_hits = 0
        roll_kills = 0
        roll_deaths = 0
        while steps_collected < rollout_len:
            view = ep["view"]
            bot = ep["bot"]
            act_dict, trans = bot.tick_train(view)
            cur_bfs_goal = bot.last_bfs_goal
            cur_bfs_wpn = bot.last_bfs_wpn
            cur_bfs_hp = bot.last_bfs_hp
            cur_clear = bot.last_foe_clear
            cur_moved = bot.last_moved
            cur_stuck = bot.stuck_turns
            cur_w = bot.last_weapon

            next_view, done, points = env.step(act_dict)
            ep["view"] = next_view

            my_id = ep["my_id"]
            sc = next_view["scores"][my_id]
            d_kills = sc["kills"] - ep["prev_kills"]
            d_deaths = sc["deaths"] - ep["prev_deaths"]
            d_score = sc["score"] - ep["prev_score"]
            ep["prev_kills"] = sc["kills"]
            ep["prev_deaths"] = sc["deaths"]
            ep["prev_score"] = sc["score"]

            d_self_kills = max(0, d_kills - d_score)
            d_enemy_kills = max(0, d_deaths - d_self_kills)
            hits = next_view["hits"]
            roll_hits += hits
            roll_kills += d_kills
            roll_deaths += d_deaths

            hit_val = WEAPON_HIT_REW[cur_w]
            rew = 2.4 * d_kills - 6.0 * d_self_kills - 2.2 * d_enemy_kills + hit_val * hits

            nme = next_view["me"]
            if nme is not None:
                my_hp = nme["health"]
                my_arm = nme["armor"]
                ehp = my_hp + my_arm
                if ep["prev_hp"] is not None:
                    dhp = my_hp - ep["prev_hp"]
                    darm = my_arm - ep["prev_arm"]
                    dehp = dhp + darm
                    if dehp < 0:
                        rew += 0.42 * dehp
                    else:
                        if dhp > 0:
                            rew += 0.36 * dhp
                        if darm > 0:
                            rew += (0.32 if ep["prev_arm"] < 4 else 0.10) * darm
                ep["prev_hp"] = my_hp
                ep["prev_arm"] = my_arm

                cur_wpns = set(nme["weapons"])
                new_wpns = cur_wpns - ep["prev_weapons"]
                for w in new_wpns:
                    if w == 5:
                        rew += 2.80
                    elif w in (3, 4):
                        rew += 2.30
                ep["prev_weapons"] = cur_wpns

                pwr_ammo = max(0, bot.ammo[3]) + max(0, bot.ammo[4]) + max(0, bot.ammo[5])
                if not new_wpns and pwr_ammo - ep["prev_pwr_ammo"] >= 4:
                    rew += 1.00
                ep["prev_pwr_ammo"] = pwr_ammo

                if not cur_clear:
                    need_heal = (my_hp <= 6) and (cur_bfs_hp is not None) and (cur_bfs_hp < 18)
                    need_wpn = (len(cur_wpns) <= 2) and (cur_bfs_wpn is not None) and (cur_bfs_wpn < 20)
                    need_arm = (
                        (ehp < 13)
                        and (cur_bfs_hp is not None)
                        and (cur_bfs_hp < 10)
                        and (cur_bfs_goal is None or cur_bfs_hp + 4 < cur_bfs_goal)
                    )
                    if need_heal:
                        if ep["prev_bfs_hp"] is not None and abs(ep["prev_bfs_hp"] - cur_bfs_hp) < 10:
                            rew += 0.08 * (ep["prev_bfs_hp"] - cur_bfs_hp)
                    elif need_wpn:
                        if ep["prev_bfs_wpn"] is not None and abs(ep["prev_bfs_wpn"] - cur_bfs_wpn) < 10:
                            rew += 0.07 * (ep["prev_bfs_wpn"] - cur_bfs_wpn)
                    elif need_arm:
                        if ep["prev_bfs_hp"] is not None and abs(ep["prev_bfs_hp"] - cur_bfs_hp) < 10:
                            rew += 0.06 * (ep["prev_bfs_hp"] - cur_bfs_hp)
                    elif cur_bfs_goal is not None:
                        if ep["prev_bfs_goal"] is not None and abs(ep["prev_bfs_goal"] - cur_bfs_goal) < 12:
                            rew += 0.055 * (ep["prev_bfs_goal"] - cur_bfs_goal)
                    if hits == 0:
                        rew -= 0.010 if (ehp >= 12 and len(cur_wpns) >= 3) else 0.005
                    if cur_moved < 5.0 or cur_stuck >= 6:
                        rew -= 0.025
                ep["prev_bfs_goal"] = cur_bfs_goal
                ep["prev_bfs_wpn"] = cur_bfs_wpn
                ep["prev_bfs_hp"] = cur_bfs_hp
            else:
                ep["prev_hp"] = None
                ep["prev_arm"] = None
                ep["prev_weapons"] = {1, 2}
                ep["prev_pwr_ammo"] = 0
                ep["prev_bfs_goal"] = None
                ep["prev_bfs_wpn"] = None
                ep["prev_bfs_hp"] = None

            if done and points is not None:
                rew += 3.5 * (points - 0.5)
                recent_pts[ep["tag"]].append(points)

            if trans is not None:
                obs_v, wm, hm, ha, disc_a, lps, val = trans
                obs_list.append(obs_v)
                wmask_list.append(wm)
                hmask_list.append(hm)
                hactive_list.append(ha)
                disc_list.append(disc_a)
                logps_list.append(lps)
                val_list.append(val)
                rew_list.append(rew)
                done_list.append(1.0 if done else 0.0)
                steps_collected += 1
            elif rew_list:
                rew_list[-1] += rew
                if done:
                    done_list[-1] = 1.0

            if done:
                tick_prog = 1.0 - env.ticks_left / total_ticks_budget
                sec_prog = 1.0 - env.seconds_left / total_secs_budget
                progress = max(0.0, min(1.0, max(tick_prog, sec_prog)))
                ep = start_episode(progress)

        last_val = 0.0
        if done_list[-1] == 0.0 and ep["view"]["me"] is not None:
            l_obs, _, _, _, _, _, _ = ep["bot"].extract_obs_and_anchors(ep["view"])
            ch1 = np.tanh(l_obs @ params["c_w1"] + params["c_b1"])
            ch2 = np.tanh(ch1 @ params["c_w2"] + params["c_b2"])
            last_val = float((ch2 @ params["c_w3"] + params["c_b3"])[0])

        M = len(rew_list)
        vals = np.array(val_list, dtype=np.float32)
        rews = np.array(rew_list, dtype=np.float32)
        dones = np.array(done_list, dtype=np.float32)
        adv = np.zeros(M, dtype=np.float32)
        gae = 0.0
        for t in range(M - 1, -1, -1):
            next_v = last_val if t == M - 1 else vals[t + 1]
            non_term = 1.0 - dones[t]
            delta = rews[t] + gamma * next_v * non_term - vals[t]
            gae = delta + gamma * gae_lam * non_term * gae
            adv[t] = gae
        ret = adv + vals

        ret_var = float(np.var(ret))
        ev = 1.0 - float(np.var(ret - vals)) / (ret_var + 1e-6) if ret_var > 1e-6 else 0.0
        recent_ev.append(ev)

        buf = {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "wmask": np.asarray(wmask_list, dtype=bool),
            "hmask": np.asarray(hmask_list, dtype=bool),
            "hactive": np.asarray(hactive_list, dtype=np.float32),
            "disc": np.asarray(disc_list, dtype=np.int64),
            "logps": np.asarray(logps_list, dtype=np.float32),
            "adv": adv,
            "ret": ret,
        }

        _ppo_update(params, act_opt, crt_opt, buf, lr=lr, ent_coef=ent_coef, rng=rng, batch_size=batch_size)

        recent_hits.append(roll_hits * 100.0 / rollout_len)
        recent_kd.append(roll_kills / max(1, roll_deaths))

        update_idx += 1
        if update_idx >= next_league_upd and stage >= 3:
            league.append(_copy_params(params))
            if len(league) > 3:
                league.pop(0)
            next_league_upd = update_idx + 18

        if update_idx % 5 == 0:
            if progress < 0.70 or len(recent_pts["fighter"]) < 15:
                env.save(params)
            else:
                d_pt = float(np.mean(recent_pts["dummy"])) if recent_pts["dummy"] else 0.5
                h_pt = float(np.mean(recent_pts["hunter"])) if recent_pts["hunter"] else 0.5
                f_pt = float(np.mean(recent_pts["fighter"]))
                comp = 0.25 * d_pt + 0.25 * h_pt + 0.50 * f_pt
                if comp >= best_comp - 0.015:
                    if comp > best_comp:
                        best_comp = comp
                    env.save(params)

        if update_idx % 15 == 0:
            d_pt = float(np.mean(recent_pts["dummy"])) if recent_pts["dummy"] else -1.0
            h_pt = float(np.mean(recent_pts["hunter"])) if recent_pts["hunter"] else -1.0
            f_pt = float(np.mean(recent_pts["fighter"])) if recent_pts["fighter"] else -1.0
            o_pt = float(np.mean(recent_pts["other"])) if recent_pts["other"] else -1.0
            env.log(
                f"upd {update_idx} S{stage} ({progress*100:.0f}%), left {env.ticks_left}t/{env.seconds_left:.0f}s, "
                f"D:{d_pt:.2f} H:{h_pt:.2f} F:{f_pt:.2f} X:{o_pt:.2f}, hits:{np.mean(recent_hits):.1f} KD:{np.mean(recent_kd):.2f} EV:{np.mean(recent_ev):.2f}"
            )
