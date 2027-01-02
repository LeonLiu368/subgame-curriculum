"""The sub-games. Each one is built so that ONE skill is needed to win.

Every game has: a success check, difficulty levels, a scripted solver that sees only what the
screen shows, the same solver with the skill switched off, a 'removed' variant (the thing the
skill needs is taken away) and a 'control' variant (an equal change that should not matter).
"""
import itertools
import math

from .engine import COLORS, MOVE, TURN, SubGame, Thing, icon, room


def face(env, x, y, tol=2.5):
    """Turn toward a point. Yields keys until aligned."""
    while abs(env.bearing(x, y)) > tol and not env.done:
        yield ("LEFT" if env.bearing(x, y) > 0 else "RIGHT",), 1


def walk(env, x, y, near=0.15):
    for _ in range(600):
        if env.done or env.dist(x, y) < near:
            return
        b = env.bearing(x, y)
        turn = ("LEFT",) if b > 3 else ("RIGHT",) if b < -3 else ()
        yield turn + (("W",) if abs(b) < 30 else ()), 1


class LeadShot(SubGame):
    id = "lead_shot"
    skill = "Predict where a moving thing will be"
    target = "Doom (rockets, moving enemies)"
    instructions = ("You stand still. A drone flies left and right at a steady speed and turns back at the ends. "
                    "Your ball is slow. Hit the drone {need} times with {shots} balls. Keys: LEFT, RIGHT, FIRE.")
    removed_note = "While a ball is in the air, the drone picks a new random direction and speed again and again."
    control_note = "While a ball is in the air, the drone changes colour again and again, at the same times."
    knobs = {1: dict(speed=.055, ball=.22, need=3, shots=4, size=.8), 2: dict(speed=.07, ball=.2, need=3, shots=4, size=.7),
             3: dict(speed=.085, ball=.18, need=3, shots=4, size=.6)}
    max_ticks = 900

    def setup(self):
        self.k.update(walk=False, crosshair=True)
        self.grid = room(16, 11)
        self.x, self.y, self.a = 8.0, 1.6, 90.0
        self.v = self.k["speed"] * self.rng.choice((-1, 1)) * self.rng.uniform(.85, 1.15)
        self.drone = Thing(self.rng.uniform(4, 12), self.rng.uniform(7.6, 8.8), "orange", "diamond", self.k["size"])
        self.ball, self.hits, self.left, self.switch = None, 0, self.k["shots"], 0
        self.things = [self.drone]
        self.instructions = self.instructions.format(**self.k)

    def rules(self, keys):
        t = self.drone
        if self.ball and self.variant != "normal" and self.tick >= self.switch:
            self.switch = self.tick + self.alt.randint(6, 12)
            if self.variant == "removed":
                self.v = self.k["speed"] * self.alt.choice((-1, 1)) * self.alt.uniform(.3, 2.2)
            else:
                t.color = self.alt.choice([c for c in ("red", "blue", "green", "purple", "orange") if c != t.color])
        t.x += self.v
        if not 2 < t.x < 14:
            self.v = math.copysign(self.v, 8 - t.x)
        if "FIRE" in keys and self.ball is None and self.left:
            r = math.radians(self.a)
            self.ball = Thing(self.x, self.y, "dark", "ball", .3)
            self.dir = (self.k["ball"] * math.cos(r), self.k["ball"] * math.sin(r))
            self.things.append(self.ball)
            self.left -= 1
        elif self.ball:
            b = self.ball
            b.x, b.y = b.x + self.dir[0], b.y + self.dir[1]
            hit = math.hypot(b.x - t.x, b.y - t.y) < t.size / 2 + .15
            if hit or self.solid(b.x, b.y):
                self.hits += hit
                self.things.remove(b)
                self.ball = None
                if self.hits >= self.k["need"]:
                    self.end(True, "enough hits")
                elif self.hits + self.left < self.k["need"]:
                    self.end(False, "too many misses")

    def hud(self, d):
        for i in range(self.k["shots"]):
            icon(d, 20 + 20 * i, 220, 6, "white" if i < self.left else "dark", "ball")
        for i in range(self.k["need"]):
            icon(d, 220 + 24 * i, 220, 8, "orange" if i < self.hits else "dark", "diamond")

    def solver(self, skill=True):
        while not self.done:
            x0, t0 = self.drone.x, self.tick
            yield (), 4                                   # watch to measure speed
            v = (self.drone.x - x0) / (self.tick - t0)
            for _ in range(200):
                x, y = self.drone.x, self.drone.y
                if skill:
                    for _ in range(6):
                        n = self.dist(x, y) / self.k["ball"] + 1
                        x = self.drone.x + v * n
                    if not 2.3 < x < 13.7:                # would bounce on the way: wait
                        x0, t0 = self.drone.x, self.tick
                        yield (), 4
                        v = (self.drone.x - x0) / (self.tick - t0)
                        continue
                if abs(self.bearing(x, y)) <= TURN / 2 + .1:
                    yield ("FIRE",), 1
                    break
                yield ("LEFT" if self.bearing(x, y) > 0 else "RIGHT",), 1
            while self.ball and not self.done:
                yield (), 1


class FirstThreat(SubGame):
    id = "first_threat"
    skill = "Choose which threat to handle first"
    target = "Doom (several enemies at once)"
    instructions = ("You stand still. Shapes roll toward you at different speeds. If one reaches you, you lose. "
                    "Your beam removes the shape at the crosshair, then needs time to recharge (bar at the bottom). "
                    "Remove all of them. Keys: LEFT, RIGHT, FIRE.")
    removed_note = "Thick fog hides the shapes until they are close, so you cannot compare arrival times."
    control_note = "The room's colours are washed out to one flat grey. The shapes stay visible."
    knobs = {1: dict(n=4, charge=34, slack=14, orders=1), 2: dict(n=5, charge=32, slack=10, orders=2),
             3: dict(n=6, charge=30, slack=6, orders=6)}
    max_ticks = 900
    LOOK = 12   # ticks the solver watches before it acts
    REACH = .7

    def setup(self):
        self.k.update(walk=False, crosshair=True)
        self.grid = room(25, 15)
        self.x, self.y, self.a = 12.5, 1.5, 90.0
        n = self.k["n"]
        for _ in range(20000):
            ang = [a + self.rng.uniform(-4, 4) for a in self._spread(n)]
            order = self.rng.sample(range(n), n)
            dist, eta = [0] * n, [0] * n
            for rank, i in enumerate(order):
                eta[i] = self.LOOK + 16 + rank * (self.k["charge"] + self.rng.uniform(0, 4)) + self.k["slack"]
                dist[i] = self.rng.uniform(4.5, 11)
            if self._safe(order, ang, eta) and not self._shortcut_wins(ang, dist, eta) and sum(
                    self._safe(o, ang, eta) for o in itertools.permutations(range(n))) <= self.k["orders"]:
                break
        else:
            raise RuntimeError("no fair layout found")
        for a, r, e in zip(ang, dist, eta):
            th = math.radians(90 + a)
            t = Thing(self.x + r * math.cos(th), self.y + r * math.sin(th), "red", "ball", .7, .36)
            t.v = (r - self.REACH) / e
            self.things.append(t)
        self.charge = 0
        if self.variant == "removed":
            self.fog = 3.2
        elif self.variant == "control":
            self.wall = self.floor = self.sky = (176, 176, 176)

    @staticmethod
    def _spread(n):
        return [-36 + 72 * i / (n - 1) for i in range(n)]

    def _shortcut_wins(self, ang, dist, eta):
        """Rules that need no thought about speed, re-applied after each shot. All must lose."""
        speed = [(d - self.REACH) / e for d, e in zip(dist, eta)]
        rules = (lambda i, t, a: dist[i] - speed[i] * t,       # nearest right now
                 lambda i, t, a: abs(ang[i] - a),              # smallest turn
                 lambda i, t, a: ang[i], lambda i, t, a: -ang[i],   # sweep across
                 lambda i, t, a: -speed[i])                    # fastest, ignoring distance
        for rule in rules:
            left, t, a, ready, ok = set(range(len(ang))), self.LOOK, 0.0, 0, True
            while left and ok:
                i = min(left, key=lambda i: rule(i, t, a))
                t = max(t + abs(ang[i] - a) / TURN + 1, ready)
                ok = t <= eta[i]
                a, ready = ang[i], t + self.k["charge"]
                left.discard(i)
            if ok:
                return True
        return False

    def _safe(self, order, ang, eta):
        t, a, ready = self.LOOK, 0.0, 0
        for i in order:
            t = max(t + abs(ang[i] - a) / TURN + 1, ready)
            if t > eta[i]:
                return False
            a, ready = ang[i], t + self.k["charge"]
        return True

    def rules(self, keys):
        self.charge = max(0, self.charge - 1)
        for t in self.things:
            if t.alive:
                d = self.dist(t.x, t.y)
                t.x += (self.x - t.x) / d * t.v
                t.y += (self.y - t.y) / d * t.v
                if self.dist(t.x, t.y) < self.REACH:
                    return self.end(False, "a shape reached you")
        if "FIRE" in keys and not self.charge:
            self.charge = self.k["charge"]
            aimed = [t for t in self.things if t.alive and abs(self.bearing(t.x, t.y)) < math.degrees(math.atan2(.35, self.dist(t.x, t.y)))]
            if aimed:
                min(aimed, key=lambda t: self.dist(t.x, t.y)).alive = False
                if not any(t.alive for t in self.things):
                    self.end(True, "all removed")

    def hud(self, d):
        d.rectangle((20, 214, 120, 226), outline=COLORS["white"])
        full = 1 - self.charge / self.k["charge"]
        d.rectangle((20, 214, 20 + 100 * full, 226), fill=COLORS["teal" if full == 1 else "grey"])
        for i, t in enumerate(x for x in self.things if x.alive):
            icon(d, 180 + 20 * i, 220, 6, "red", "ball")

    def solver(self, skill=True):
        seen_at = {}        # every shape seen so far -> (tick, distance) when first seen

        def look():
            for t in self.visible():
                seen_at.setdefault(t, (self.tick, self.dist(t.x, t.y)))
            return [t for t in seen_at if t.alive]

        def eta(t):
            t0, d0 = seen_at[t]
            v = (d0 - self.dist(t.x, t.y)) / max(self.tick - t0, 1)
            return (self.dist(t.x, t.y) - self.REACH) / v if v > 0 else 0

        look()
        yield (), self.LOOK
        while not self.done:
            known = look()
            if not known:
                yield ("LEFT" if self.tick % 60 < 30 else "RIGHT",), 1    # sweep and search
                continue
            t = min(known, key=eta if skill else lambda t: self.dist(t.x, t.y))
            yield from face(self, t.x, t.y, TURN / 2 + .1)
            while self.charge and not self.done:
                look()
                yield (), 1
            yield ("FIRE",), 1


class DarkDoors(SubGame):
    id = "dark_doors"
    skill = "Remember where things are"
    target = "Doom (keys and doors), Minecraft (finding the way back)"
    instructions = ("A hallway has 6 coloured doors. Walk to the key at the far end. It shows which doors to open and "
                    "in what order (bottom bar). When you take the key, all doors turn grey. Walk into the right "
                    "doors in order. One wrong door and you lose. Keys: W, S, A, D, LEFT, RIGHT.")
    removed_note = "When you take the key, the doors also swap places, so what you remember is wrong."
    control_note = "When you take the key, the walls and floor change colour. The doors stay in place."
    knobs = {1: dict(doors=6, seq=2), 2: dict(doors=8, seq=2), 3: dict(doors=8, seq=3)}
    max_ticks = 1400

    def setup(self):
        n = self.k["doors"]
        L = n + 6
        self.grid = room(L, 5)
        self.x, self.y, self.a = 1.5, 2.5, 0.0
        spots = [(4 + 2 * i + s, 4 * s) for i in range(n // 2) for s in (0, 1)]
        cols = self.rng.sample(["red", "blue", "green", "yellow", "purple", "orange", "teal", "pink"], n)
        self.door = dict(zip(spots, cols))
        self.seq = self.rng.sample(cols, self.k["seq"])
        self.key = Thing(L - 1.5, 2.5, "white", "cross", .5, .4)
        self.things, self.have, self.opened = [self.key], False, []
        self.paint()

    def paint(self):
        self.tiles = {p: COLORS["grey" if self.have else c] for p, c in self.door.items()}
        self.tiles |= {p: COLORS["white"] for p in self.opened}

    def rules(self, keys):
        if not self.have:
            if self.dist(self.key.x, self.key.y) < .5:
                self.have = True
                self.key.alive = False
                if self.variant == "removed":
                    cols, spots = list(self.door.values()), list(self.door)
                    while True:     # nobody keeps their old place
                        new = self.alt.sample(cols, len(cols))
                        if all(a != b for a, b in zip(new, cols)):
                            break
                    self.door = dict(zip(spots, new))
                elif self.variant == "control":
                    self.wall, self.floor = (150, 176, 196), (110, 128, 120)
                self.paint()
            return
        # a door opens when you walk into it
        cx = int(self.x)
        touch = (cx, 0) if self.y < 1.36 else (cx, 4) if self.y > 3.64 else None
        if touch in self.door and touch not in self.opened and "W" in keys:
            if self.door[touch] != self.seq[len(self.opened)]:
                return self.end(False, "wrong door")
            self.opened.append(touch)
            self.paint()
            if len(self.opened) == len(self.seq):
                self.end(True, "all doors opened")

    def hud(self, d):
        if self.have:
            for i, c in enumerate(self.seq):
                d.rectangle((20 + 44 * i, 208, 50 + 44 * i, 232), fill=COLORS[c],
                            outline=COLORS["white"] if i == len(self.opened) else None, width=3)
        else:
            icon(d, 30, 220, 10, "white", "cross")

    def sees(self, spot):
        x, y = spot[0] + .5, 1.0 if spot[1] == 0 else 4.0
        return abs(self.bearing(x, y)) < 42 and self.dist(x, y) < 6

    def solver(self, skill=True):
        memory = {}
        for keys, n in walk(self, self.key.x, self.key.y, .45):
            if not self.have:
                memory |= {c: p for p, c in self.door.items() if self.sees(p)}
            yield keys, n
        for c in self.seq:
            p = memory[c] if skill and c in memory else self.alt.choice([q for q in self.door if q not in self.opened])
            yield from walk(self, self.x, 2.5)
            yield from walk(self, p[0] + .5, 2.5)
            yield from self._enter(p)

    def _enter(self, p):
        n = len(self.opened)
        y = 0 if p[1] == 0 else 5
        for _ in range(120):
            if self.done or len(self.opened) > n:
                return
            b = self.bearing(p[0] + .5, y)
            yield (("LEFT",) if b > 3 else ("RIGHT",) if b < -3 else ()) + (("W",) if abs(b) < 15 else ()), 1


class BuildOrder(SubGame):
    id = "build_order"
    skill = "Order steps by what depends on what"
    target = "Minecraft (wood, then table, then pickaxe)"
    instructions = ("Shapes stand in a room. Touch a shape to make it. The bottom bar shows the rules: each shape "
                    "needs the small shapes below it first. Touching a shape too early loses. Make the "
                    "shape in the white box. Keys: W, S, A, D, LEFT, RIGHT.")
    removed_note = "The rules show grey squares instead of what each shape needs."
    control_note = "The same number of grey squares are added in an unused part of the bar. The rules stay visible."
    knobs = {1: dict(n=5, free=2), 2: dict(n=6, free=3), 3: dict(n=7, free=4)}
    max_ticks = 1600
    LOOKS = [("red", "ball"), ("blue", "square"), ("green", "triangle"), ("yellow", "diamond"), ("purple", "cross"),
             ("orange", "square"), ("teal", "ball")]

    def setup(self):
        n = self.k["n"]
        self.grid = room(12, 12)
        self.x, self.y, self.a = 6.0, 6.0, self.rng.choice((0.0, 90.0, 180.0, 270.0))
        for _ in range(20000):
            need = {0: []}
            for i in range(1, n):
                need[i] = sorted(self.rng.sample(range(i), min(i, self.rng.choice((1, 1, 2)))))
            if all(any(i in need[j] for j in range(i + 1, n)) for i in range(n - 1)) and self._orders(need, n) <= self.k["free"]:
                break
        looks = self.rng.sample(self.LOOKS, n)
        ring = [(6 + 4 * math.cos(2 * math.pi * i / n + .4), 6 + 4 * math.sin(2 * math.pi * i / n + .4)) for i in range(n)]
        self.rng.shuffle(ring)
        self.need, self.made, self.n = need, [], n
        self.things = [Thing(x, y, c, s, .8, .42, name=i) for i, ((x, y), (c, s)) in enumerate(zip(ring, looks))]
        self.rows = self.rng.sample(range(n), n)          # the rule list is not in the right order

    @staticmethod
    def _orders(need, n):
        return sum(all(set(need[v]) <= set(p[:i]) for i, v in enumerate(p)) for p in itertools.permutations(range(n)))

    def rules(self, keys):
        for t in self.things:
            if t.alive and self.dist(t.x, t.y) < .6:
                if not set(self.need[t.name]) <= set(self.made):
                    return self.end(False, "made too early")
                self.made.append(t.name)
                t.alive = False
                if t.name == self.n - 1:
                    self.end(True, "goal made")

    def hud(self, d):
        w = 320 // self.n
        for col, i in enumerate(self.rows):
            t, x = self.things[i], col * w
            icon(d, x + 11, 211, 7, t.color if i not in self.made else "dark", t.shape)
            if i == self.n - 1:
                d.rectangle((x + 1, 201, x + 21, 221), outline=COLORS["white"])
            for j, p in enumerate(self.need[i]):
                q = self.things[p]
                if self.variant == "removed":
                    icon(d, x + 11 + 14 * j, 230, 5, "grey", "square")
                else:
                    icon(d, x + 11 + 14 * j, 230, 5, q.color, q.shape)
                    if self.variant == "control":
                        icon(d, x + 27 + 11 * j, 211, 4, "grey", "square")

    def solver(self, skill=True):
        rules = {} if self.variant == "removed" else self.need   # exactly what the bar shows
        while not self.done:
            left = [t for t in self.things if t.alive]
            ready = [t for t in left if skill and rules and set(rules[t.name]) <= set(self.made)]
            t = min(ready or left, key=lambda t: self.dist(t.x, t.y))
            yield from self._go(t)

    def _go(self, t):
        """Walk to a shape and keep clear of the others."""
        for _ in range(400):
            if self.done or not t.alive:
                return
            x, y = t.x, t.y
            for o in self.things:
                if o is not t and o.alive:
                    d, along = self._off_path(o, t)
                    if along and abs(d) < .95:
                        x, y = 6.0, 6.0         # go through the middle, which is always empty
            if (x, y) == (6.0, 6.0) and self.dist(6, 6) < .3:
                x, y = t.x, t.y
            b = self.bearing(x, y)
            yield (("LEFT",) if b > 3 else ("RIGHT",) if b < -3 else ()) + (("W",) if abs(b) < 12 else ()), 1

    def _off_path(self, o, t):
        L = self.dist(t.x, t.y)
        ux, uy = (t.x - self.x) / L, (t.y - self.y) / L
        ox, oy = o.x - self.x, o.y - self.y
        a = ox * ux + oy * uy
        return ox * uy - oy * ux, 0 < a < L


GAMES = {g.id: g for g in (LeadShot, FirstThreat, DarkDoors, BuildOrder)}
