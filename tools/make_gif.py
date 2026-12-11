#!/usr/bin/env python3
"""GIF of a replay saved by tools/record.cpp, in the web game's style.

    pip install cairocffi pillow
    python3 tools/make_gif.py results/replay.csv results/2048_final.gif

Normal speed from 30 moves before the first 32768 to 90 moves after it, then a fast
forward that speeds up and slows down gradually, and the last 30 moves slowing down
until no move is left.
"""
import sys

import cairocffi as cairo
from PIL import Image

SCALE = 1.5                     # drawn at 1.5 times the 525 x 606 layout
OUT_W, OUT_H = 788, 909
W, H = 525, 606
CELL, GAP, TOP = 115, 13, 81    # tile size, space between tiles, board's y
PAGE, BOARD, EMPTY, DARK, LIGHT = 0xFAF8EF, 0xBBADA0, 0xCDC1B4, 0x776E65, 0xF9F6F2
TILE = [0xEEE4DA, 0xEDE0C8, 0xF2B179, 0xF59563, 0xF67C5F, 0xF65E3B, 0xEDCF72, 0xEDCC61,
        0xEDC850, 0xEDC53F, 0xEDC22E]   # 2 .. 2048
SUPER = 0x3C3A32                         # 4096 and above, as in the original game
BEFORE, AFTER, LAST = 30, 90, 30         # normal moves before/after 32768, final slow moves
CRUISE, RAMP = 50, 1.15                  # fast forward: top moves per frame, growth per frame


def color(ctx, c):
    ctx.set_source_rgb(((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255)


def box(ctx, x, y, w, h, r, c):
    pi = 3.141592653589793
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, pi / 2)
    ctx.arc(x + r, y + h - r, r, pi / 2, pi)
    ctx.arc(x + r, y + r, r, pi, 1.5 * pi)
    ctx.close_path()
    color(ctx, c)
    ctx.fill()


def text(ctx, s, x, y, size, c, align="center"):
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    xb, _, w, _, _, _ = ctx.text_extents(s)
    x -= {"left": xb, "center": w / 2 + xb, "right": w + xb}[align]
    ctx.move_to(x, y)
    color(ctx, c)
    ctx.show_text(s)


def pos(cell):
    return GAP + (cell % 4) * (CELL + GAP), TOP + GAP + (cell // 4) * (CELL + GAP)


def tile(ctx, x, y, e):
    box(ctx, x, y, CELL, CELL, 6, TILE[e - 1] if e <= 11 else SUPER)
    s = str(1 << e)
    size = {1: 43, 2: 43, 3: 36, 4: 30, 5: 25}[len(s)]
    text(ctx, s, x + CELL / 2, y + CELL / 2 + size * 0.36, size, DARK if e <= 2 else LIGHT)


def slide(board, direction):
    """Result of a move (0 up, 1 right, 2 down, 3 left) and each tile's path."""
    out, paths = [0] * 16, []
    for line in range(4):
        cells = [line + 4 * k if direction in (0, 2) else 4 * line + k for k in range(4)]
        if direction in (1, 2):
            cells.reverse()
        n, can_merge = 0, False
        for c in cells:
            e = board[c]
            if not e:
                continue
            if can_merge and out[cells[n - 1]] == e:
                out[cells[n - 1]] += 1
                can_merge = False
                paths.append((c, cells[n - 1], e))
            else:
                out[cells[n]] = e
                paths.append((c, cells[n], e))
                n += 1
                can_merge = True
    return out, paths


def paths_between(before, after):
    for d in range(4):
        out, paths = slide(before, d)
        extra = [i for i in range(16) if out[i] != after[i]]
        if out != before and len(extra) == 1 and out[extra[0]] == 0 and after[extra[0]] in (1, 2):
            return paths
    raise ValueError("these two boards are not one move apart")


def draw(board, score, best, moving=None, progress=0.0):
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, OUT_W, OUT_H)
    ctx = cairo.Context(surface)
    ctx.scale(SCALE, SCALE)
    color(ctx, PAGE)
    ctx.paint()
    text(ctx, f"Score {score:,}", 15, 48, 25, DARK, "left")
    text(ctx, f"Best tile {1 << best}", W - 14, 48, 25, DARK, "right")
    box(ctx, 0, TOP, W, W, 12, BOARD)
    for c in range(16):
        box(ctx, *pos(c), CELL, CELL, 6, EMPTY)
    if moving is None:
        for c, e in enumerate(board):
            if e:
                tile(ctx, *pos(c), e)
    else:
        for src, dst, e in moving:
            (x0, y0), (x1, y1) = pos(src), pos(dst)
            tile(ctx, x0 + (x1 - x0) * progress, y0 + (y1 - y0) * progress, e)
    surface.flush()
    size = (OUT_W, OUT_H)
    return Image.frombuffer("RGBA", size, bytes(surface.get_data()), "raw", "BGRA", 0, 1).convert("RGB")


def main(src, out):
    boards, scores = [], []
    with open(src) as f:
        next(f)
        for line in f:
            b, s = line.split(",")
            b = int(b, 16)
            boards.append([(b >> (4 * i)) & 15 for i in range(16)])
            scores.append(int(s))
    big = next(i for i, b in enumerate(boards) if max(b) == 15)
    death = len(boards) - 1
    start, fast, slow = big - BEFORE, big + AFTER, death - LAST
    frames, times = [], []

    def still(i, ms):
        frames.append(draw(boards[i], scores[i], max(boards[i])))
        times.append(ms)

    def play(i, sliding, settled):
        """Move i: one frame with the tiles halfway, then the new board."""
        paths = paths_between(boards[i - 1], boards[i])
        frames.append(draw(None, scores[i - 1], max(boards[i - 1]), paths, 0.6))
        times.append(sliding)
        still(i, settled)

    still(start, 60)                            # no wait before the first move
    for i in range(start + 1, fast + 1):        # 10 moves per second, easing up to 17
        k = max(0, i - (fast - 20)) / 20
        play(i, 40 if k < 0.5 else 30, 60 - int(round(3 * k)) * 10)

    # Moves per frame grow 1, 1.15, 1.32 ... up to CRUISE, and shrink the same way.
    ramp, step = [], 1.0
    while step < CRUISE:
        ramp.append(step)
        step *= RAMP
    cruise = max(0, round((slow - fast - 2 * sum(ramp)) / CRUISE))
    steps = ramp + [CRUISE] * cruise + ramp[::-1]
    scale = (slow - fast) / sum(steps)          # so that it ends exactly at `slow`
    at = fast
    for step in steps:
        at += step * scale
        still(min(slow, round(at)), 50)

    for i in range(slow + 1, death + 1):        # from 14 to 2 moves per second
        k = ((i - slow) / (death - slow)) ** 2
        play(i, 40, int(round((30 + 440 * k) / 10)) * 10)
    times[-1] = 4000                            # hold on the final board

    # One palette for the whole GIF, built from frames across the replay.
    sample = frames[::max(1, len(frames) // 12)] + [frames[-1]]
    sheet = Image.new("RGB", (OUT_W, OUT_H * len(sample)))
    for k, f in enumerate(sample):
        sheet.paste(f, (0, k * OUT_H))
    palette = sheet.quantize(colors=255, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=times, loop=0)
    print(f"{out}: {sum(times) / 1000:.0f} s, {len(frames)} frames, ends at move {death:,} with {scores[death]:,}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
