"""Shared sprite-drawing code for the new notebooks (05 colors, 06-07 bounce).

Everything here is COPIED UNCHANGED from 03a_rotation_v2_generator_runA / 03b_rotation_v2_generator_runB:
random shapes, the 12 marks, the fit test, the colors, the v1 shapes and render().
The old notebooks (01-04b) don't import this file; they keep their own copies, so
nothing about them changes. 05 and 06 re-run Check 11 to prove this file still draws
exactly what 01 drew.

New code (bounce-only) is at the bottom, clearly marked.
"""
import colorsys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- random shapes (03a, 4a)
N_POINTS = 96          # how many directions we sample for a blob outline

def polar_to_points(theta, r):
    """Directions theta (radians) and distances r -> (n, 2) corners, y up.
    Rescaled so the farthest point is exactly 1, like the v1 shapes."""
    r = np.asarray(r, dtype=float)
    r = r / r.max()
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)

def random_polygon(rng, n_min=3, n_max=9, r_min=0.4, wobble=0.3):
    """n corners: roughly evenly spaced directions (each nudged by up to `wobble` of a gap),
    each at a random distance between r_min and 1."""
    n = rng.integers(n_min, n_max + 1)
    gap = 2 * np.pi / n
    theta = rng.uniform(0, 2 * np.pi) + gap * np.arange(n) + rng.uniform(-wobble, wobble, n) * gap
    r = rng.uniform(r_min, 1.0, n)
    return polar_to_points(theta, r)

def random_blob(rng, n_waves=3, max_amp=0.25):
    """A smooth outline: radius = 1 + a few cosine waves. Wave k goes round the shape
    `freq` times (2-5 bumps) with height `amp`."""
    theta = np.linspace(0, 2 * np.pi, N_POINTS, endpoint=False)
    r = np.ones(N_POINTS)
    for _ in range(n_waves):
        freq = rng.integers(2, 6)
        amp = rng.uniform(0, max_amp)
        r += amp * np.cos(freq * theta + rng.uniform(0, 2 * np.pi))
    return polar_to_points(theta, r)

# ---------------------------------------------------------------- marks (01, unchanged)
ANCHOR_X, MARK_SIZE = 0.34, 0.16

def dot(cx, cy, r, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)

def box(cx, cy, half_w, half_h):
    return np.array([[cx - half_w, cy - half_h], [cx + half_w, cy - half_h],
                     [cx + half_w, cy + half_h], [cx - half_w, cy + half_h]])

half = np.linspace(-np.pi / 2, np.pi / 2, 12)
MARKS = {
    "dot":         [dot(0, 0, 1)],
    "square":      [box(0, 0, 0.7, 0.7)],
    "triangle":    [np.array([[1, 0], [-0.8, 0.9], [-0.8, -0.9]])],
    "T":           [box(0.55, 0, 0.25, 0.9), box(-0.2, 0, 0.55, 0.25)],
    "bar_out":     [box(0, 0, 1, 0.35)],
    "bar_across":  [box(0, 0, 0.35, 1)],
    "two_dots":    [dot(0, 0.6, 0.4), dot(0, -0.6, 0.4)],
    "three_dots":  [dot(0.55, 0, 0.36), dot(-0.4, 0.6, 0.36), dot(-0.4, -0.6, 0.36)],
    "plus":        [box(0, 0, 1, 0.3), box(0, 0, 0.3, 1)],
    "L":           [box(-0.45, 0, 0.25, 0.9), box(0.1, -0.65, 0.6, 0.25)],
    "arrowhead":   [np.array([[1, 0], [-0.9, 0.9], [-0.3, 0], [-0.9, -0.9]])],
    "half_dot":    [np.stack([-0.4 + 1.2 * np.cos(half), 1.2 * np.sin(half)], axis=1)],
}

def place(mark, anchor_x, size):
    reach = max(np.linalg.norm(poly, axis=1).max() for poly in mark)
    return [poly / reach * size + [anchor_x, 0.0] for poly in mark]

IDENTIFIERS = {name: place(m, ANCHOR_X, MARK_SIZE) for name, m in MARKS.items()}

def mask(polys, res=256, scale=0.4):
    img = Image.new("L", (res, res), 0)
    d = ImageDraw.Draw(img)
    for p in polys:
        d.polygon([(res / 2 + x * res * scale, res / 2 - y * res * scale) for x, y in p], fill=255)
    return img

# ---------------------------------------------------------------- fit test (03a, 4b)
MARGIN_PX = 10
ALL_MARKS = np.array(mask([p for polys in IDENTIFIERS.values() for p in polys])) > 0

def fits(pts, margin_px=MARGIN_PX):
    """True if every mark sits inside the shape, at least margin_px clear of its outline."""
    inside = np.array(mask([pts]).filter(ImageFilter.MinFilter(2 * margin_px + 1))) > 0
    return not (ALL_MARKS & ~inside).any()

def random_shape(rng, stats=None):
    """Keep drawing (half polygons, half blobs) until one fits all the marks. Returns (kind, corners)."""
    while True:
        kind = "polygon" if rng.random() < 0.5 else "blob"
        pts = random_polygon(rng) if kind == "polygon" else random_blob(rng)
        ok = fits(pts)
        if stats is not None:
            stats.setdefault(kind, [0, 0]); stats[kind][0] += 1; stats[kind][1] += (not ok)
        if ok:
            return kind, pts

# ---------------------------------------------------------------- colors, v1 shapes, render (01 / 03a)
COLOR_NAMES = ["red", "orange", "yellow", "lime", "green", "mint",
               "cyan", "sky", "blue", "violet", "magenta", "pink"]
COLORS = {}
for i, name in enumerate(COLOR_NAMES):
    r, g, b = colorsys.hsv_to_rgb(i / 12, 0.65, 0.95)
    COLORS[name] = (int(r * 255), int(g * 255), int(b * 255))

def regular_polygon(n, start_deg=90):
    angles = np.deg2rad(start_deg + 360 * np.arange(n) / n)
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)

def star(points=5, inner=0.55, start_deg=90):
    outer = regular_polygon(points, start_deg)
    inner_pts = inner * regular_polygon(points, start_deg=start_deg + 180 / points)
    out = np.empty((2 * points, 2)); out[0::2] = outer; out[1::2] = inner_pts
    return out

w = 0.35
t = np.linspace(0, np.pi, 24)
V1_SHAPES = {
    "circle":     regular_polygon(48),
    "triangle":   regular_polygon(3, start_deg=0),
    "square":     regular_polygon(4, start_deg=45),
    "diamond":    regular_polygon(4) * [0.7, 1.0],
    "pentagon":   regular_polygon(5),
    "hexagon":    regular_polygon(6),
    "octagon":    regular_polygon(8, start_deg=22.5),
    "star":       star(5, start_deg=0),
    "plus":       np.array([[-w, 1], [w, 1], [w, w], [1, w], [1, -w], [w, -w],
                            [w, -1], [-w, -1], [-w, -w], [-1, -w], [-1, w], [-w, w]]),
    "rectangle":  np.array([[-1, -0.55], [1, -0.55], [1, 0.55], [-1, 0.55]]),
    "trapezoid":  np.array([[-1, -0.7], [1, -0.7], [0.5, 0.7], [-0.5, 0.7]]),
    "dome":       np.stack([np.cos(t), np.sin(t) - 0.5], axis=1),
}
del w, t

SIZE = 64
UNIT = SIZE * 0.36
BG = (255, 255, 255)
INK = (25, 25, 25)
SS = 4
STEP_DEG = 15
FRAMES_PER_TURN = 360 // STEP_DEG

def render(shape_pts, identifier, color, x_off=0, y_off=0, angle=0, scale_x=1, scale_y=1,
           size=SIZE, smooth=True):
    """Same as 01, except shape_pts is the (n, 2) array of corners, not a name."""
    k = SS if smooth else 1
    big = size * k
    img = Image.new("RGB", (big, big), BG)
    draw = ImageDraw.Draw(img)
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)],
                    [np.sin(a),  np.cos(a)]])
    def to_pixels(pts):
        p = pts @ rot.T
        p = p * [scale_x, scale_y]
        px = big / 2 + (x_off + p[:, 0] * UNIT) * k
        py = big / 2 - (y_off + p[:, 1] * UNIT) * k
        return list(zip(px, py))
    draw.polygon(to_pixels(shape_pts), fill=color, outline=INK, width=2 * k)
    for poly in IDENTIFIERS[identifier]:
        draw.polygon(to_pixels(poly), fill=INK)
    if smooth:
        img = img.resize((size, size), Image.BOX)
    return np.array(img)

def render_cycle(shape_pts, identifier, color, phase=0.0):
    return np.stack([render(shape_pts, identifier, color, angle=phase + i * STEP_DEG)
                     for i in range(FRAMES_PER_TURN)])

# ================================================================ NEW: wall bounce (06)
WALLS = ["right", "left"]          # the action label: which side the wall is on
BOUNCE_FRAMES = 16                 # frame 0 = just touching the wall, then 15 frames of wobble
SPRING_PERIOD = 10                 # frames per squash-stretch wobble
SPRING_DECAY = 0.22                # how fast the wobble dies out, per frame

def squash_curve(amp, n=BOUNCE_FRAMES, period=SPRING_PERIOD, decay=SPRING_DECAY):
    """How wide the sprite is on each frame (1 = normal) after hitting a wall.
    A damped spring: squashes first (< 1), overshoots into a stretch (> 1), settles at 1.
    `amp` = how hard it hit."""
    t = np.arange(n)
    return 1 - amp * np.exp(-decay * t) * np.sin(2 * np.pi * t / period)

def render_bounce(shape_pts, identifier, color, angle, amp, wall="right"):
    """One bounce clip, (BOUNCE_FRAMES, 64, 64, 3). The sprite keeps its angle; it gets narrower
    (scale_x) and taller (scale_y = 1 / scale_x, so its area stays the same), with the side
    touching the wall pinned in place."""
    a = np.deg2rad(angle)
    xs = (shape_pts @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T)[:, 0]
    edge = xs.max() if wall == "right" else xs.min()        # x of the side touching the wall
    frames = []
    for sx in squash_curve(amp):
        x_off = edge * UNIT * (1 - sx)                       # slide so that edge doesn't move
        frames.append(render(shape_pts, identifier, color, x_off=x_off, angle=angle,
                             scale_x=sx, scale_y=1 / sx))
    return np.stack(frames)
