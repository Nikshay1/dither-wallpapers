#!/usr/bin/env python3
"""Render seamless looping dither-gradient wallpapers.

  ./render.py                       all eight, 1920x1080
  ./render.py halftone truchet      just these
  ./render.py --seed 7 --flow 12    different shapes, twice as fast
  ./render.py --still 5 halftone    one PNG frame at 5s, for quick tweaking
"""
import argparse
import os
import subprocess
from multiprocessing import get_context

import numpy as np


def rgb(*hexes):
    return np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes], np.float32)


def ramp(colors, v):
    """Blend smoothly through colors as v goes 0..1."""
    p = np.clip(v, 0, 1) * (len(colors) - 1)
    i = np.minimum(p.astype(int), len(colors) - 2)
    f = (p - i)[..., None]
    return colors[i] * (1 - f) + colors[i + 1] * f


def steps(colors, v):
    """Pick the nearest flat color as v goes 0..1."""
    return colors[np.clip((v * len(colors)).astype(int), 0, len(colors) - 1)]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def grow(cells, size, h, w):
    """Blow a grid of cells up to pixels."""
    return cells.repeat(size, 0).repeat(size, 1)[:h, :w]


def pack(color):
    """Squeeze float RGB into one uint32 a pixel, which is quick to look up."""
    c = np.clip(color + .5, 0, 255).astype(np.uint32)
    return c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16


class Field:
    """Domain-warped gradient noise, 0..1, repeating exactly once per loop."""

    def __init__(self, seed, flow):
        rng = np.random.default_rng(seed)
        self.flow = flow
        self.perm = rng.permutation(256)
        g = rng.normal(size=(256, 3))
        self.grad = (g / np.linalg.norm(g, axis=1, keepdims=True)).astype(np.float32)

    def noise(self, x, y, phase, salt):
        z = phase * self.flow
        xi, yi, zi = np.floor(x).astype(int), np.floor(y).astype(int), int(z)
        xf, yf, zf = x - xi, y - yi, z - zi
        u, v, w = (t * t * t * (t * (t * 6 - 15) + 10) for t in (xf, yf, zf))
        out = 0
        for dz in (0, 1):
            pz = self.perm[((zi + dz) % self.flow + salt * 37) & 255]
            for dy in (0, 1):
                py = self.perm[(yi + dy + pz) & 255]
                for dx in (0, 1):
                    g = self.grad[self.perm[(xi + dx + py) & 255]]
                    dot = g[..., 0] * (xf - dx) + g[..., 1] * (yf - dy) + g[..., 2] * (zf - dz)
                    out = out + dot * (u if dx else 1 - u) * (v if dy else 1 - v) * (w if dz else 1 - w)
        return out

    def __call__(self, px, py, phase, scale=620, salt=0):
        x, y = px / scale + 11.3, py / scale + 5.7
        wx = self.noise(x * .8, y * .8, phase, salt + 1)
        wy = self.noise(x * .8 + 9, y * .8 + 4, phase, salt + 2)
        x, y = x + 1.1 * wx, y + 1.1 * wy
        n = self.noise(x, y, phase, salt + 3) + .3 * self.noise(x * 2.1, y * 2.1, phase, salt + 4)
        return np.clip(.5 + .88 * n, 0, 1)


class Pattern:
    def __init__(self, w, h, seed, flow):
        self.w, self.h = w, h
        self.field = Field(seed, flow)
        self.rng = np.random.default_rng(seed + 1)
        c = self.cell
        self.rows, self.cols = -(-h // c), -(-w // c)
        self.cy, self.cx = np.mgrid[:self.rows, :self.cols] * float(c) + c / 2
        self.y, self.x = np.mgrid[:h, :w].astype(np.float32) + .5
        # Pixel position inside its cell, measured from the cell's center.
        self.lx, self.ly = self.x % c - c / 2, self.y % c - c / 2
        self.rand = self.rng.random((self.rows, self.cols)).astype(np.float32)
        self.cell_id = self.grow(np.arange(self.rows * self.cols).reshape(self.rows, self.cols))

    def zones(self, zone, count):
        """Split every cell into numbered zones, for paint() to color."""
        self.index = (self.cell_id * count + zone).astype(np.intp)

    def paint(self, table):
        """Color each pixel from table[row, col, zone]."""
        return pack(table).ravel()[self.index]

    def cells(self, phase):
        return self.field(self.cx, self.cy, phase)

    def grow(self, a):
        return grow(a, self.cell, self.h, self.w)


class Mosaic(Pattern):
    """Soft blue-to-orange tiles."""
    cell = 12
    colors = rgb("18296a", "2a3d8f", "3b54b8", "586cd3", "8089e0", "aeaaea",
                 "cdbfe0", "e2cacb", "f7d3b0", "f7b68c", "f29464", "ec6e3c")

    def __init__(self, *a):
        super().__init__(*a)
        self.zones((self.x % self.cell < 1) | (self.y % self.cell < 1), 2)

    def frame(self, t):
        v = smooth(.12, .88, self.cells(t)) + (self.rand - .5) * .11
        tile = steps(self.colors, v)
        return self.paint(np.stack([tile, tile + (rgb("5a5078")[0] - tile) * .28], 2))


class Halftone(Pattern):
    """Yellow, orange, red and black dots."""
    cell = 10
    bg = rgb("fcd349")[0]
    ink = rgb("f0841c", "c73819", "1a1814")
    radii = np.arange(0, 7.5, .125)

    def __init__(self, *a):
        super().__init__(*a)
        self.zones((np.hypot(self.lx, self.ly) * 8).round().astype(int), len(self.radii))

    def frame(self, t):
        v = self.cells(t)
        # Orange dots swell, turn red at the rim, then black ones overlap.
        r = np.where(v < .5, smooth(.2, .5, v) * 4.2, np.where(v < .57, 4.6, 5.1 + smooth(.57, .85, v) * 1.7))
        ink = self.ink[(v > .47).astype(int) + (v > .57)]
        cover = np.clip(r[..., None] - self.radii + .5, 0, 1) * (r > .3)[..., None]
        return self.paint(mix(self.bg, ink[:, :, None], cover))


class Circuit(Pattern):
    """Mint clouds over black, with outlined squares and orange sparks."""
    cell = 8
    light = rgb("8aeed3", "a9f3df", "cdf9ec", "eafff8")
    black, dot, line, fill, spark = rgb("020c09", "179c80", "8fe8d0", "0a4a40", "ff5a36")

    def __init__(self, *a):
        super().__init__(*a)
        self.rand2 = self.rng.random(self.rand.shape)
        self.sparks = self.rng.random(self.rand.shape) < .012
        self.zones(np.maximum(abs(self.lx), abs(self.ly)).astype(int), 4)

    def frame(self, t):
        v = self.cells(t)
        d = np.arange(4) + .5
        n = v + (self.rand - .5) * .16
        size = np.round(smooth(.26, .5, n) * 2.4)
        table = mix(self.black, self.dot, d < size[..., None])
        table[n > .47] = np.where((d < 2)[:, None], self.fill, np.where((d < 3)[:, None], self.line, self.black))
        lit = v + (self.rand2 - .5) * .07 > .575
        table[lit] = ramp(self.light, (v - .57) / .25 + (self.rand - .5) * .4)[lit][:, None]
        table[(self.sparks & (v > .3))[..., None] & (d < 3)] = self.spark
        return self.paint(table)


class Dashes(Pattern):
    """Rounded dashes on cream that stretch from specks to solid bars."""
    cell = 10
    pitch = 27
    bg = rgb("f5ede2")[0]
    ink = rgb("e8912f", "e8582a", "b8322f", "8c2139", "5a1735", "220d25", "220d25")

    def frame(self, t):
        rows = np.arange(self.rows)
        # Each row slides a whole number of pitches per loop, so it lands
        # exactly where it started.
        shift = (rows % 2) * .5 + .22 * np.sin(rows * 1.9) + t * np.where(rows % 2, 1, -1)
        off = shift[:, None] * self.pitch
        cx = (np.arange(-2, self.w // self.pitch + 3) + .5) * self.pitch
        gx = cx[None] + off
        v = self.field(gx, np.broadcast_to(self.cy[:, :1], gx.shape), t)
        v = v.astype(np.float32)
        x = self.x[:1] - off.astype(np.float32)
        k = np.floor(x / self.pitch)
        i = np.clip(k.astype(int) + 2, 0, gx.shape[1] - 1)
        # Everything but the vertical position is shared by a whole row of dashes.
        half = np.take_along_axis(np.clip((v - .27) / .43, 0, 1) * (self.pitch / 2 - .7), i, 1)
        color = ramp(self.ink, (np.take_along_axis(v, i, 1) - .32) / .48)
        dx = abs(x - (k + .5) * self.pitch)
        r = np.minimum(half, 2.4)
        tall = np.minimum(3.5, half * 2.4)
        qx = (dx - half + r)[:, None]
        qy = abs(self.ly[:self.cell, :1])[None] + (r - tall)[:, None]
        r = r[:, None]
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        cover = np.clip(.5 - d, 0, 1) * (half > .35)[:, None]
        return pack(mix(self.bg, color[:, None], cover)).reshape(-1, self.w)[:self.h]


class Moss(Pattern):
    """Green pixels scattering out of dark clumps."""
    cell = 6
    bg = rgb("f1f5e6")[0]
    ink = rgb("b5dc98", "5dba68", "35985a", "17804f", "0f6245", "094a39", "073f31")

    def __init__(self, *a):
        super().__init__(*a)
        self.tint = self.rng.random(self.rand.shape)

    def frame(self, t):
        # Heavier toward the top, like the original.
        v = self.cells(t) + .22 * (.42 - self.cy / self.h)
        on = np.clip((v - .4) / .42, 0, 1) > self.rand * .97 + .015
        tint = ramp(self.ink, (v - .4) / .46 + (self.tint - .5) * .22)
        return self.grow(pack(np.where(on[..., None], tint, self.bg)))


class Triangles(Pattern):
    """Half-square triangles in plum, rose and peach."""
    cell = 20
    colors = rgb("280f2b", "782954", "d9536f", "f1a284", "fbe7d2")

    def __init__(self, *a):
        super().__init__(*a)
        flip = self.grow(self.rng.random(self.rand.shape) < .5)
        self.zones(np.where(flip, -self.lx, self.lx) <= self.ly, 2)
        self.jit = self.rng.random((2, *self.rand.shape)) - .5

    def frame(self, t):
        v = smooth(.14, .86, self.cells(t))
        return self.paint(np.stack([steps(self.colors, v + j * .42) for j in self.jit], 2))


class Truchet(Pattern):
    """Black ribbons looping on white, swelling until they merge."""
    cell = 27
    bg = rgb("f1f2ee")[0]
    ink = rgb("4a4a46", "1c1c19", "090907")

    def __init__(self, *a):
        super().__init__(*a)
        lx = np.where(self.grow(self.rng.random(self.rand.shape) < .5), -self.lx, self.lx)
        h = self.cell / 2
        # Distance to the nearer of the tile's two quarter arcs.
        d = np.minimum(abs(np.hypot(lx + h, self.ly + h) - h), abs(np.hypot(lx - h, self.ly - h) - h))
        self.d = (d * 8).round().astype(np.int32)
        self.gx, self.gy = np.meshgrid(np.arange(0, self.w + 8, 8.), np.arange(0, self.h + 8, 8.))
        # The field is smooth, so it is sampled every 8px and interpolated.
        self.at_x, self.at_y = self.x[:1] / 8, self.y[:, :1] / 8
        v = np.linspace(0, 1, 2048)[:, None]
        cover = np.clip(.4 + np.clip((v - .24) / .5, 0, 1) * 8 - np.arange(self.d.max() + 1) / 8 + .5, 0, 1)
        self.table = pack(mix(self.bg, ramp(self.ink, (v - .2) / .3), cover))

    @staticmethod
    def lerp(a, at, axis):
        i = at.astype(int).ravel()
        lo, hi = np.take(a, i, axis), np.take(a, i + 1, axis)
        return lo + (hi - lo) * (at % 1)

    def frame(self, t):
        v = self.field(self.gx, self.gy, t).astype(np.float32)
        v = self.lerp(self.lerp(v, self.at_y, 0), self.at_x, 1)
        return self.table.ravel()[(v * 2047).astype(np.int32) * self.table.shape[1] + self.d]


class Quadtree(Pattern):
    """Blue and cream squares that split where the field gets busy."""
    cell = 8
    colors = rgb("fbf0d9", "b8def5", "55a2ed", "1d48c6", "0b1b45")

    def __init__(self, *a):
        super().__init__(*a)
        self.levels = []
        lines = 0
        for n, size in enumerate((64, 32, 16, 8)):
            rows, cols = -(-self.h // size), -(-self.w // size)
            cy, cx = np.mgrid[:rows, :cols] * float(size) + size / 2
            self.levels.append((size, cx, cy, self.rng.random((rows, cols)), self.rng.random((rows, cols))))
            lines = lines | self.border(size) << n
        # Each pixel's zone records which grid sizes have a line through it.
        self.zones(lines | self.border(4) << 4, 32)

    def border(self, size):
        return ((self.x % size < 1) | (self.y % size < 1)).astype(int)

    def frame(self, t):
        color = np.zeros((self.rows, self.cols, 3), np.float32)
        lines = np.zeros((self.rows, self.cols), int)
        todo = np.ones((self.rows, self.cols), bool)
        for n, (size, cx, cy, r1, r2) in enumerate(self.levels):
            up = lambda a: grow(a, size // self.cell, self.rows, self.cols)
            busy = self.field(cx, cy, t, scale=760, salt=20)
            stop = busy + (r1 - .5) * .2 < (.46, .51, .55, 9)[n]
            v = np.clip((self.field(cx, cy, t) - .27) / .62, 0, 1)
            c = np.clip(((v + (r2 - .5) * (.12, .2, .26, .34)[n]) * 5).astype(int), 0, 4)
            here = todo & up(stop)
            color[here] = up(self.colors[c])[here]
            # The smallest cream squares get an extra, finer grid.
            lines[here] = up(np.where((n == 3) & (c == 0), 1 << n | 16, 1 << n))[here]
            todo &= ~here
        drawn = (lines[..., None] & np.arange(32)) > 0
        return self.paint(color[:, :, None] * (1 - .13 * drawn[..., None]))


PATTERNS = {"mosaic": Mosaic, "halftone": Halftone, "circuit": Circuit, "dashes": Dashes,
            "moss": Moss, "triangles": Triangles, "truchet": Truchet, "quadtree": Quadtree}


def encoder(crf):
    """Encode on the NVIDIA card when there is one, otherwise on the CPU."""
    if os.path.exists("/dev/nvidia0"):
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-g", "300",
                "-spatial-aq", "1"]
    return ["-c:v", "libx264", "-preset", "medium", "-tune", "animation", "-crf", str(crf)]


current = None  # The pattern being rendered, inherited by the forked workers.


def frame_bytes(phase):
    return current.frame(phase).astype("<u4").tobytes()


def render(name, o):
    global current
    current = PATTERNS[name](o.width, o.height, o.seed + 10 * list(PATTERNS).index(name), o.flow)
    size = f"{o.width}x{o.height}"
    raw = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb0", "-s", size, "-r", str(o.fps), "-i", "-"]
    if o.still is not None:
        out = f"{o.out}/{name}.png"
        subprocess.run([*raw, "-frames:v", "1", out], input=frame_bytes(o.still / o.seconds % 1), check=True)
        return out
    out, total = f"{o.out}/dither-{name}.mp4", o.seconds * o.fps
    enc = subprocess.Popen([*raw, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                            *encoder(o.crf),
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with get_context("fork").Pool() as pool:
        for frame in pool.imap(frame_bytes, (i / total for i in range(total))):
            enc.stdin.write(frame)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError(f"ffmpeg failed on {name}")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="*", metavar="pattern", help=", ".join(PATTERNS))
    a.add_argument("--width", type=int, default=1920)
    a.add_argument("--height", type=int, default=1080)
    a.add_argument("--fps", type=int, default=30)
    a.add_argument("--seconds", type=int, default=30, help="loop length")
    a.add_argument("--flow", type=int, default=6, help="how far the shapes travel per loop; higher is faster")
    a.add_argument("--seed", type=int, default=3)
    a.add_argument("--crf", type=int, default=22, help="lower is sharper and larger")
    a.add_argument("--still", type=float, metavar="SECOND")
    a.add_argument("--out", default="out")
    o = a.parse_args()
    for n in o.names:
        if n not in PATTERNS:
            a.error(f"unknown pattern {n}; choose from {', '.join(PATTERNS)}")
    os.makedirs(o.out, exist_ok=True)
    for n in o.names or PATTERNS:
        print(render(n, o), flush=True)


if __name__ == "__main__":
    main()
