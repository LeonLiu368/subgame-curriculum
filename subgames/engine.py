"""Small first-person engine for the sub-games. Original look: flat paper colours, plain shapes.

Keys match a first-person game: W/S move, A/D strafe, LEFT/RIGHT turn, FIRE. One action holds keys
for some ticks. The world waits for the agent, so model speed never matters.
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw

W, H, HUD = 320, 200, 40           # 3D view 320x200 plus a 40-pixel bar = 320x240
FOV = math.radians(90)
TURN, MOVE = 4.0, 0.10             # degrees and cells per tick
MAX_HOLD = 60
KEYS = ("W", "S", "A", "D", "LEFT", "RIGHT", "FIRE")
COLORS = {"red": (214, 72, 66), "blue": (58, 110, 200), "green": (70, 160, 92), "yellow": (232, 186, 52),
          "purple": (142, 84, 176), "orange": (232, 130, 50), "teal": (52, 164, 168), "pink": (232, 130, 170),
          "grey": (120, 120, 126), "dark": (62, 62, 70), "white": (245, 245, 240)}
_PLANE = math.tan(FOV / 2)
_CAM = np.linspace(-1, 1, W)


def wrap(deg):
    return (deg + 180) % 360 - 180


class Thing:
    """A flat shape that always faces the player."""

    def __init__(self, x, y, color, shape="ball", size=0.5, height=0.5, name=""):
        self.x, self.y, self.color, self.shape = x, y, color, shape
        self.size, self.height, self.name, self.alive = size, height, name, True


class SubGame:
    """Base class. Subclasses set the map, things and rules, and a scripted solver."""

    id = skill = target = instructions = removed_note = control_note = ""
    knobs = {}            # level -> dict of settings
    max_ticks = 1500

    def __init__(self, seed, variant="normal", level=1):
        assert variant in ("normal", "removed", "control")
        self.seed, self.variant, self.level = seed, variant, level
        self.rng = random.Random(f"{self.id}-{seed}-{level}")     # same layout in every variant
        self.alt = random.Random(f"{self.id}-{seed}-{level}-alt")  # variant-only randomness
        self.k = dict(self.knobs[level])
        self.tick, self.done, self.success, self.reason = 0, False, False, ""
        self.things, self.tiles = [], {}
        self.wall, self.floor, self.sky = (206, 196, 178), (150, 142, 128), (226, 230, 232)
        self.fog = None
        self.setup()
        self.instructions += (f" One tick turns {TURN:.0f} degrees" + (f" or moves {MOVE} wall panels" if self.k.get("walk", True) else "")
                              + f". The view is 90 degrees wide. One action can last up to {MAX_HOLD} ticks. The world "
                              f"only moves when you act. You have {self.max_ticks} ticks.")

    # ---- rules, filled in by each sub-game
    def setup(self): ...
    def rules(self, keys): ...
    def hud(self, d): ...
    def solver(self, skill=True): ...

    # ---- agent interface
    def step(self, keys=(), ticks=1):
        """Hold keys for some ticks. Returns (image, done)."""
        keys = {k for k in keys if k in KEYS}
        for _ in range(max(1, min(int(ticks), MAX_HOLD))):
            if self.done:
                break
            self._move(keys)
            self.rules(keys)
            self.tick += 1
            if not self.done and self.tick >= self.max_ticks:
                self.end(False, "out of time")
        return self.render(), self.done

    def advance(self, keys=(), ticks=1):
        """Same as step, without drawing (for fast checks)."""
        r, self.render = self.render, lambda: None
        try:
            self.step(keys, ticks)
        finally:
            self.render = r

    def end(self, ok, why):
        self.done, self.success, self.reason = True, ok, why

    def solid(self, x, y):
        return self.grid[int(y), int(x)] != 0

    def _move(self, keys):
        self.a = (self.a + TURN * (("LEFT" in keys) - ("RIGHT" in keys))) % 360
        if not self.k.get("walk", True):
            return
        f, s, r = ("W" in keys) - ("S" in keys), ("A" in keys) - ("D" in keys), math.radians(self.a)
        dx, dy = MOVE * (f * math.cos(r) - s * math.sin(r)), MOVE * (f * math.sin(r) + s * math.cos(r))
        pad = 0.22
        if not self.solid(self.x + dx + math.copysign(pad, dx), self.y):
            self.x += dx
        if not self.solid(self.x, self.y + dy + math.copysign(pad, dy)):
            self.y += dy

    # ---- geometry helpers for rules and solvers
    def bearing(self, x, y):
        return wrap(math.degrees(math.atan2(y - self.y, x - self.x)) - self.a)

    def dist(self, x, y):
        return math.hypot(x - self.x, y - self.y)

    def clear(self, x, y):
        d = self.dist(x, y)
        n = int(d / 0.05)
        return all(not self.solid(self.x + (x - self.x) * i / n, self.y + (y - self.y) * i / n) for i in range(1, n))

    def visible(self):
        return [t for t in self.things if t.alive and abs(self.bearing(t.x, t.y)) < 44
                and (self.fog is None or self.dist(t.x, t.y) < self.fog) and self.clear(t.x, t.y)]

    # ---- drawing
    def render(self):
        r = math.radians(self.a)
        # world y grows to the player's left, so the screen's right side is -perpendicular
        rx = math.cos(r) + math.sin(r) * _PLANE * _CAM
        ry = math.sin(r) - math.cos(r) * _PLANE * _CAM
        depth, side, mx, my = self._cast(rx, ry)
        hh = np.minimum(H / np.maximum(depth, 1e-3), 4000)
        yy = np.arange(H)[:, None]
        img = np.where(yy[..., None] < H / 2, np.array(self.sky), np.array(self.floor)).astype(float)
        img = np.repeat(img, W, axis=1)
        col = np.array([self.tiles.get((int(a), int(b)), self.wall) for a, b in zip(mx, my)], float)
        hit = np.where(side == 0, self.y + depth * ry, self.x + depth * rx) % 1
        shade = (1 - 0.14 * side) * (1 - np.clip(depth / 40, 0, .35)) * np.where((hit < .03) | (hit > .97), .82, 1)
        on = np.abs(yy - H / 2) < hh / 2
        img = np.where(on[..., None], (col * shade[:, None])[None], img)
        if self.fog:
            d = np.where(on, depth[None], (H / 2) / np.maximum(np.abs(yy - H / 2), 1))
            f = np.clip((d - self.fog * .75) / (self.fog * .25), 0, 1)[..., None]
            img = img * (1 - f) + 190 * f
        self._sprites(img, depth, r)
        im = Image.new("RGB", (W, H + HUD), (38, 38, 44))
        im.paste(Image.fromarray(img.astype(np.uint8)), (0, 0))
        d = ImageDraw.Draw(im)
        if self.k.get("crosshair"):
            d.line((W / 2 - 5, H / 2, W / 2 + 5, H / 2), fill=(30, 30, 30))
            d.line((W / 2, H / 2 - 5, W / 2, H / 2 + 5), fill=(30, 30, 30))
        self.hud(d)
        return im

    def _cast(self, rx, ry):
        mx, my = np.full(W, int(self.x)), np.full(W, int(self.y))
        with np.errstate(divide="ignore"):
            ddx, ddy = np.abs(1 / rx), np.abs(1 / ry)
        sx, sy = np.where(rx < 0, -1, 1), np.where(ry < 0, -1, 1)
        tx = np.where(rx < 0, self.x - mx, mx + 1 - self.x) * ddx
        ty = np.where(ry < 0, self.y - my, my + 1 - self.y) * ddy
        side, live = np.zeros(W, int), np.ones(W, bool)
        for _ in range(sum(self.grid.shape)):
            gx = (tx < ty) & live
            gy = ~(tx < ty) & live
            tx, mx = np.where(gx, tx + ddx, tx), np.where(gx, mx + sx, mx)
            ty, my = np.where(gy, ty + ddy, ty), np.where(gy, my + sy, my)
            side = np.where(gx, 0, np.where(gy, 1, side))
            live &= self.grid[my, mx] == 0
            if not live.any():
                break
        return np.where(side == 0, tx - ddx, ty - ddy), side, mx, my

    def _sprites(self, img, depth, r):
        for t in sorted((t for t in self.things if t.alive), key=lambda t: -self.dist(t.x, t.y)):
            dx, dy = t.x - self.x, t.y - self.y
            z = dx * math.cos(r) + dy * math.sin(r)
            if z < 0.15 or (self.fog and z > self.fog):
                continue
            cx = W / 2 * (1 + (dx * math.sin(r) - dy * math.cos(r)) / (z * _PLANE))
            cy, rad = H / 2 + (0.5 - t.height) * H / z, t.size / 2 * H / z
            x0, x1, y0, y1 = int(max(cx - rad, 0)), int(min(cx + rad + 1, W)), int(max(cy - rad, 0)), int(min(cy + rad + 1, H))
            if x0 >= x1 or y0 >= y1:
                continue
            u, v = np.meshgrid((np.arange(x0, x1) - cx) / rad, (np.arange(y0, y1) - cy) / rad)
            m = shape_mask(t.shape, u, v)
            edge = m & ~shape_mask(t.shape, u * 1.18, v * 1.18)
            see = (z < depth[x0:x1])[None]
            c, box = np.array(COLORS[t.color], float), img[y0:y1, x0:x1]
            box[m & see] = c
            box[edge & see] = c * .6


def shape_mask(s, u, v):
    if s == "ball":
        return u * u + v * v <= 1
    if s == "diamond":
        return np.abs(u) + np.abs(v) <= 1
    if s == "triangle":
        return (v <= .9) & (v >= -1 + 2 * np.abs(u) * .95)
    if s == "cross":
        return (np.minimum(np.abs(u), np.abs(v)) < .34) & (np.maximum(np.abs(u), np.abs(v)) <= 1)
    return np.maximum(np.abs(u), np.abs(v)) <= .85  # square


def icon(d, x, y, r, color, shape):
    """Small version of a shape for the HUD bar."""
    n = np.linspace(-1, 1, 2 * r + 1)
    u, v = np.meshgrid(n, n)
    c = COLORS[color]
    for j, i in zip(*np.nonzero(shape_mask(shape, u, v))):
        d.point((x - r + int(i), y - r + int(j)), fill=c)


def room(w, h):
    g = np.ones((h, w), int)
    g[1:-1, 1:-1] = 0
    return g
