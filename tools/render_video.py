#!/usr/bin/env python3
"""Turns a replay saved by tools/record.cpp into a square, sped-up MP4.

    pip install cairocffi numpy scipy      (ffmpeg must be installed)
    python3 tools/render_video.py results/replay.csv results/2048_32768.mp4

The video starts slowly, speeds up through the middle of the game, slows down
again just before the first 32768 tile and holds on it.
"""
import math
import subprocess
import sys

import cairocffi as cairo
import numpy as np
from scipy.interpolate import PchipInterpolator

W = H = 1080
FPS = 30
BG, PANEL, EMPTY = (0x0E1220,), (0x1A2033,), (0x252D45,)
# Own palette (dark blue -> teal -> green -> amber -> pink), exponent 1..15.
COLORS = [0x34405F, 0x3B5079, 0x3F6794, 0x3D82A6, 0x359DA8, 0x34B49A, 0x55C684, 0x86D06C,
          0xBCD455, 0xEACB47, 0xF6AE45, 0xF68C4C, 0xF16A60, 0xE5508A, 0xFFD75E]
FONT = "DejaVu Sans"


def rgb(c):
    return ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255


def box(ctx, x, y, w, h, r, color):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()
    ctx.set_source_rgb(*rgb(color))
    ctx.fill()


def text(ctx, s, x, y, size, color=0xFFFFFF, align="center", bold=True):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    xb, _, w, _, _, _ = ctx.text_extents(s)
    if align == "center":
        x -= w / 2 + xb
    elif align == "right":
        x -= w + xb
    ctx.move_to(x, y)
    ctx.set_source_rgb(*rgb(color))
    ctx.show_text(s)


def main(src, out):
    boards, scores = [], []
    with open(src) as f:
        next(f)
        for line in f:
            b, s = line.split(",")
            b = int(b, 16)
            boards.append([(b >> (4 * i)) & 15 for i in range(16)])
            scores.append(int(s))
    top = [max(b) for b in boards]
    end = next((i for i, m in enumerate(top) if m == 15), len(boards) - 1)

    # (seconds, move): monotone smooth interpolation gives gradual speed changes.
    keys_t = [0, 3, 8, 28, 33, 38]
    keys_m = [0, 25, 400, end - 260, end - 45, end]
    pace = PchipInterpolator(keys_t, keys_m)
    hold = 4
    total = (keys_t[-1] + hold) * FPS

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surface)
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)

    size, gap, bx, by = 168, 16, 172, 232
    for frame in range(total):
        t = frame / FPS
        i = end if t >= keys_t[-1] else min(end, int(round(float(pace(t)))))
        ctx.set_source_rgb(*rgb(BG[0]))
        ctx.paint()

        text(ctx, "My AI playing 2048", W / 2, 78, 52)
        for x, label, value in ((172, "MOVE", f"{i:,}"), (420, "SCORE", f"{scores[i]:,}"),
                                (668, "BEST TILE", str(1 << top[i]))):
            box(ctx, x, 108, 240, 96, 14, PANEL[0])
            text(ctx, label, x + 120, 139, 19, 0x8C96B8)
            text(ctx, value, x + 120, 184, 36)

        side = 4 * size + 5 * gap
        box(ctx, bx, by, side, side, 22, PANEL[0])
        for c in range(16):
            x = bx + gap + (c % 4) * (size + gap)
            y = by + gap + (c // 4) * (size + gap)
            e = boards[i][c]
            if e == 0:
                box(ctx, x, y, size, size, 14, EMPTY[0])
                continue
            if e == 15:  # glow around the 32768
                pulse = 7 + 4 * math.sin(t * 6)
                box(ctx, x - pulse, y - pulse, size + 2 * pulse, size + 2 * pulse, 20, 0xFFF3C4)
            box(ctx, x, y, size, size, 14, COLORS[e - 1])
            s = str(1 << e)
            fs = 72 if len(s) <= 2 else 64 if len(s) == 3 else 52 if len(s) == 4 else 42
            text(ctx, s, x + size / 2, y + size / 2 + fs * 0.36, fs, 0x14182A if 8 <= e else 0xFFFFFF)

        # Milestones light up as they are reached.
        for k, e in enumerate((11, 12, 13, 14, 15)):
            x = 172 + k * 150
            done = top[i] >= e
            box(ctx, x, 1000, 136, 56, 12, COLORS[e - 1] if done else PANEL[0])
            text(ctx, str(1 << e), x + 68, 1037, 28, 0x14182A if done else 0x5A6488)

        surface.flush()
        ff.stdin.write(bytes(surface.get_data()))
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print(f"{out}: {total / FPS:.0f} s, {end:,} moves up to the first {1 << top[end]}, score {scores[end]:,}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
