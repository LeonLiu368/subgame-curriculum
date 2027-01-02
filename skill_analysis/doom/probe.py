"""Skill knock-out analysis in Doom (ViZDoom).

A scripted agent plays a real Doom scenario with game-state access. We switch off ONE
skill at a time and measure how much the score drops. A big drop means the scenario
needs that skill. No language model is used, so this costs nothing to run.

    python probe.py --episodes 30 --out results.json
"""
import argparse
import heapq
import json
import math
import os
import random
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import vizdoom as vzd

B = vzd.Button
CELL = 32


def wrap(a):
    return (a + 180) % 360 - 180


class Sim:
    """Thin wrapper: object positions, wall geometry, simple motor control."""

    def __init__(self, scenario, seed, buttons):
        g = vzd.DoomGame()
        g.load_config(f"{vzd.scenarios_path}/{scenario}.cfg")
        g.set_window_visible(False)
        g.set_objects_info_enabled(True)
        g.set_sectors_info_enabled(True)
        g.set_available_buttons(buttons)
        g.set_available_game_variables([vzd.GameVariable.HEALTH, vzd.GameVariable.KILLCOUNT])
        g.set_seed(seed)
        g.set_doom_config_path(os.path.join(tempfile.gettempdir(), f"vizdoom_{os.getpid()}.ini"))
        g.init()
        g.new_episode()
        self.g, self.buttons, self.hist, self.vel = g, buttons, {}, {}
        self.rng = random.Random(seed)
        st = g.get_state()
        self.walls = [(l.x1, l.y1, l.x2, l.y2) for s in st.sectors for l in s.lines if l.is_blocking]
        self.observe()

    def observe(self):
        st = self.g.get_state()
        if st is None:
            return False
        self.tic = self.g.get_episode_time()
        V = vzd.GameVariable
        self.x, self.y, self.a = (self.g.get_game_variable(v) for v in (V.POSITION_X, V.POSITION_Y, V.ANGLE))
        self.objs, now = {}, {}
        for o in st.objects:
            p = (o.position_x, o.position_y)
            if o.name == "DoomPlayer":  # maps can hold spare player bodies; never trust these
                continue
            self.objs[o.id] = (o.name, *p)
            now[o.id] = (self.tic, *p)
            # Doom monsters move in jumps every few tics, so average over 12 tics
            h = self.hist.setdefault(o.id, deque(maxlen=13))
            h.append(now[o.id])
            if h[-1][0] > h[0][0]:
                t0, x0, y0 = h[0]
                self.vel[o.id] = ((p[0] - x0) / (self.tic - t0), (p[1] - y0) / (self.tic - t0))
        return True

    def act(self, tics=1, **kw):
        names = {b.name: i for i, b in enumerate(self.buttons)}
        a = [0.0] * len(self.buttons)
        for k, v in kw.items():
            a[names[k]] = v
        r = self.g.make_action(a, tics)
        return r

    def done(self):
        return self.g.is_episode_finished()

    def bearing(self, x, y):
        return wrap(math.degrees(math.atan2(y - self.y, x - self.x)) - self.a)

    def dist(self, x, y):
        return math.hypot(x - self.x, y - self.y)

    def clear(self, x0, y0, x1, y1):
        """True if no wall crosses the segment."""
        for ax, ay, bx, by in self.walls:
            d = (x1 - x0) * (by - ay) - (y1 - y0) * (bx - ax)
            if abs(d) < 1e-9:
                continue
            t = ((ax - x0) * (by - ay) - (ay - y0) * (bx - ax)) / d
            u = ((ax - x0) * (y1 - y0) - (ay - y0) * (x1 - x0)) / d
            if 0 <= t <= 1 and 0 <= u <= 1:
                return False
        return True


# ---------------------------------------------------------------- predict_position
def predict_position(seed, lead=True):
    """One slow rocket, one moving monster. Skill: predict where it will be."""
    s = Sim("predict_position", seed, [B.TURN_LEFT_RIGHT_DELTA, B.ATTACK])
    total, fired, tics = 0, 0, 0
    SPEED, WINDUP = 20.0, 8
    while not s.done():
        mon = [(i, o) for i, o in s.objs.items() if o[0] == "Cacodemon"]
        cmd = {}
        if mon and not fired:  # one shot only
            i, (_, x, y) = mon[0]
            if lead and i in s.vel:
                vx, vy = s.vel[i]
                t = WINDUP + s.dist(x, y) / SPEED
                for _ in range(4):
                    t = WINDUP + s.dist(x + vx * t, y + vy * t) / SPEED
                x, y = x + vx * t, y + vy * t
            b = s.bearing(x, y)
            cmd["TURN_LEFT_RIGHT_DELTA"] = -b
            tics += 1
            if tics > 20 and abs(b) < 2:
                cmd["ATTACK"] = fired = 1
        total += s.act(**cmd)
        if not s.done():
            s.observe()
    s.g.close()
    return float(total > 0)


# ---------------------------------------------------------------- defend_the_center
MONSTERS = {"Demon", "MarineChainsawVzd"}


def defend_the_center(seed, triage="arrival", aim=True):
    """Standing still in a ring of monsters, 26 bullets. Skills: triage, save ammo."""
    s = Sim("defend_the_center", seed, [B.TURN_LEFT_RIGHT_DELTA, B.ATTACK])
    target = None
    TURN = 6.0
    while not s.done():
        mons = {i: o for i, o in s.objs.items() if o[0] in MONSTERS}
        cmd = {}
        if mons:
            if triage == "nearest":
                target = min(mons, key=lambda i: s.dist(*mons[i][1:]))
            elif triage == "arrival":
                def eta(i):
                    _, x, y = mons[i]
                    vx, vy = s.vel.get(i, (0, 0))
                    d = s.dist(x, y)
                    close = -((x - s.x) * vx + (y - s.y) * vy) / max(d, 1)
                    return d / max(close, 2.0) + abs(s.bearing(x, y)) / TURN
                if target not in mons or s.tic % 10 == 0:
                    target = min(mons, key=eta)
            elif target not in mons:
                target = s.rng.choice(sorted(mons))
            _, x, y = mons[target]
            b = s.bearing(x, y)
            cmd["TURN_LEFT_RIGHT_DELTA"] = -max(-TURN, min(TURN, b))
            hit_angle = math.degrees(math.atan2(16, max(s.dist(x, y), 1)))
            if not aim or (abs(b) < hit_angle and s.dist(x, y) < 450):
                cmd["ATTACK"] = 1
        s.act(**cmd)
        if not s.done():
            s.observe()
    k = s.g.get_game_variable(vzd.GameVariable.KILLCOUNT)
    s.g.close()
    return float(k)


# ---------------------------------------------------------------- my_way_home
def my_way_home(seed, memory="full"):
    """Rooms and corridors, hidden goal. Skill: remember where you have been.

    The agent only knows cells it has SEEN. memory='none' forgets all but the current view.
    """
    s = Sim("my_way_home", seed, [B.TURN_LEFT_RIGHT_DELTA, B.MOVE_FORWARD])
    xs = [v for w in s.walls for v in (w[0], w[2])]
    ys = [v for w in s.walls for v in (w[1], w[3])]
    x0, y0 = min(xs), min(ys)
    nx, ny = int((max(xs) - x0) / CELL) + 1, int((max(ys) - y0) / CELL) + 1
    mid = lambda c: (x0 + (c[0] + .5) * CELL, y0 + (c[1] + .5) * CELL)
    cell = lambda x, y: (int((x - x0) / CELL), int((y - y0) / CELL))
    edge = {}

    def open_(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in edge:
            edge[k] = s.clear(*mid(a), *mid(b))
        return edge[k]

    def nbrs(c):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < nx and 0 <= n[1] < ny and open_(c, n):
                yield n

    view_cache = {}

    def view(c):
        if c not in view_cache:
            view_cache[c] = {(i, j) for i in range(nx) for j in range(ny)
                             if abs(i - c[0]) + abs(j - c[1]) < 22 and s.clear(*mid(c), *mid((i, j)))}
        return view_cache[c]

    known, path, total, goal, been = set(), [], 0, None, set()
    while not s.done():
        c = cell(s.x, s.y)
        seen = view(c)
        known = (known | seen) if memory == "full" else set(seen)
        been.add(c)
        for n, x, y in s.objs.values():
            if n == "GreenArmor" and s.clear(s.x, s.y, x, y):
                goal = cell(x, y)
        if not path or (goal and path[-1] != goal):
            # Dijkstra over known cells to the goal, else to a frontier cell
            dist, prev, pq, ends = {c: 0}, {}, [(0, c)], []
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                if u != c and (u == goal if goal else any(n not in known for n in nbrs(u))):
                    ends.append(u)
                    if goal or memory == "full":
                        break
                for n in nbrs(u):
                    if n in known and d + 1 < dist.get(n, 1e9):
                        dist[n], prev[n] = d + 1, u
                        heapq.heappush(pq, (d + 1, n))
            if ends:
                e = ends[0] if (goal or memory == "full") else s.rng.choice(ends)
            else:
                e = s.rng.choice([n for n in nbrs(c)] or [c])
                prev.setdefault(e, c)
            path = []
            while e != c:
                path.insert(0, e)
                e = prev[e]
        if path:
            tx, ty = mid(path[0])
            if s.dist(tx, ty) < 14:
                path.pop(0)
            b = s.bearing(tx, ty)
            total += s.act(TURN_LEFT_RIGHT_DELTA=-max(-12, min(12, b)), MOVE_FORWARD=float(abs(b) < 25))
        else:
            total += s.act(MOVE_FORWARD=1)
        if not s.done():
            s.observe()
    s.g.close()
    return float(total > 0)


# ---------------------------------------------------------------- deathmatch
FOES = {"Zombieman", "ShotgunGuy", "ChaingunGuy", "MarineChainsawVzd", "Demon", "HellKnight",
        "DoomImp", "Cacodemon", "BaronOfHell", "Revenant", "Spectre", "LostSoul"}
HEAL = {"Medikit", "Stimpack"}
AMMO = {"ClipBox", "ShellBox", "RocketBox", "CellPack"}
GUNS = {"Chaingun", "SuperShotgun", "PlasmaRifle"}


def deathmatch(seed, triage=True, heal=True, supply=True, save_ammo=True):
    """Arena with monsters, guns, ammo and medkits: the closest to a full Doom game here."""
    s = Sim("deathmatch", seed, [B.TURN_LEFT_RIGHT_DELTA, B.ATTACK, B.MOVE_FORWARD,
                                 B.MOVE_LEFT_RIGHT_DELTA, B.SELECT_NEXT_WEAPON])
    G, V = 48, vzd.GameVariable
    edge, path, goal, target, strafe = {}, [], None, None, 6
    cell = lambda x, y: (math.floor(x / G), math.floor(y / G))
    mid = lambda c: ((c[0] + .5) * G, (c[1] + .5) * G)

    def nbrs(c):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            k = (c, n) if c < n else (n, c)
            if k not in edge:
                edge[k] = s.clear(*mid(c), *mid(n))
            if edge[k]:
                yield n

    def route(goals):
        src = cell(s.x, s.y)
        prev, q = {src: None}, deque([src])
        while q and len(prev) < 4000:
            u = q.popleft()
            if u in goals:
                out = []
                while u != src:
                    out.insert(0, u)
                    u = prev[u]
                return out
            for n in nbrs(u):
                if n not in prev:
                    prev[n] = u
                    q.append(n)
        return []

    stuck, last = 0, (0, 0)
    while not s.done():
        hp = s.g.get_game_variable(V.HEALTH)
        ammo = s.g.get_game_variable(V.SELECTED_WEAPON_AMMO)
        gun = s.g.get_game_variable(V.SELECTED_WEAPON)
        foes = {i: o for i, o in s.objs.items() if o[0] in FOES}
        if s.tic % 4 == 0 or target not in foes:
            seen = {i: o for i, o in foes.items() if s.dist(*o[1:]) < 1100 and s.clear(s.x, s.y, *o[1:])}
            if not seen:
                target = None
            elif triage:
                target = min(seen, key=lambda i: s.dist(*seen[i][1:]) + 3 * abs(s.bearing(*seen[i][1:])))
            elif target not in seen:
                target = s.rng.choice(sorted(seen))
        cmd = {}
        want = None
        if heal and hp < 60:
            want = HEAL
        elif supply and (gun < 3 or ammo < 15):
            want = (GUNS | AMMO) if gun < 3 else AMMO
        if s.tic % 35 == 0 or not path:
            goals = {cell(x, y) for n, x, y in s.objs.values() if want and n in want}
            if not goals:
                goals = {cell(s.x + s.rng.uniform(-500, 500), s.y + s.rng.uniform(-500, 500))}
            path = route(goals) or path
        if target:
            b = s.bearing(*foes[target][1:])
            cmd["TURN_LEFT_RIGHT_DELTA"] = -max(-12, min(12, b))
            if not save_ammo or abs(b) < math.degrees(math.atan2(18, s.dist(*foes[target][1:]))):
                cmd["ATTACK"] = 1
        if path and (want or not target):
            tx, ty = mid(path[0])
            if s.dist(tx, ty) < 22:
                path.pop(0)
            b = s.bearing(tx, ty)
            if not target or (want and hp < 60 and heal):
                cmd["TURN_LEFT_RIGHT_DELTA"] = -max(-14, min(14, b))
                cmd["MOVE_FORWARD"] = float(abs(b) < 40)
        elif target:
            if s.tic % 20 == 0:
                strafe = -strafe
            cmd["MOVE_LEFT_RIGHT_DELTA"] = strafe
        if ammo < 1 and s.tic % 15 == 0:
            cmd["SELECT_NEXT_WEAPON"] = 1
        s.act(**cmd)
        if not s.done():
            s.observe()
            stuck = stuck + 1 if math.hypot(s.x - last[0], s.y - last[1]) < 1 and cmd.get("MOVE_FORWARD") else 0
            last = (s.x, s.y)
            if stuck > 12:
                path, stuck = [], 0
    k = s.g.get_game_variable(V.KILLCOUNT)
    s.g.close()
    return float(k)


EXPERIMENTS = {
    # name: (function, unit, {arm: kwargs}); first arm = all skills on
    "predict_position": (predict_position, "hit rate", {
        "all skills": {}, "no prediction (aims at current spot)": {"lead": False}}),
    "defend_the_center": (defend_the_center, "kills", {
        "all skills": {}, "no triage (random target)": {"triage": "random"},
        "half triage (nearest, ignores speed)": {"triage": "nearest"},
        "no ammo saving (always fires)": {"aim": False}}),
    "my_way_home": (my_way_home, "goal found", {
        "all skills": {}, "no spatial memory (current view only)": {"memory": "none"}}),
    "deathmatch": (deathmatch, "kills", {
        "all skills": {}, "no triage (random target)": {"triage": False},
        "no retreat to heal": {"heal": False}, "no resupply (guns, ammo)": {"supply": False},
        "no ammo saving (always fires)": {"save_ammo": False}}),
}


def run(job):
    exp, arm, seed = job
    fn, _, arms = EXPERIMENTS[exp]
    return fn(seed, **arms[arm])


def paired_ci(full, cut, n=4000):
    """Mean drop (full - cut) on the same seeds, with a 95% bootstrap interval."""
    r, d = random.Random(0), [a - b for a, b in zip(full, cut)]
    m = sorted(sum(r.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(.025 * n)], m[int(.975 * n)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--only")
    p.add_argument("--out")
    a = p.parse_args()
    jobs = [(e, arm, a.first_seed + i) for e, (_, _, arms) in EXPERIMENTS.items()
            if not a.only or e == a.only for arm in arms for i in range(a.episodes)]
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for (e, arm, _), v in zip(jobs, ex.map(run, jobs)):
            res.setdefault(e, {}).setdefault(arm, []).append(v)
    for e, arms in res.items():
        print(e, f"({EXPERIMENTS[e][1]})")
        full = arms["all skills"]
        for arm, v in arms.items():
            drop = "" if arm == "all skills" else "  drop %.2f [%.2f, %.2f]" % paired_ci(full, v)
            print(f"  {sum(v)/len(v):6.2f}  {arm}{drop}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
