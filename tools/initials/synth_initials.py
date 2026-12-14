"""Synthetic decorated initial letters (drop caps) with labels.

Printed sefarim and Hebrew/Yiddish books open chapters with a big letter set
in an ornamental box: a black letter with a white outline on a dense floral
woodcut ground, a white letter in a black box, an outlined or hatched letter,
a letter in a medallion, a plain letter in a ruled frame. Tesseract cannot
read most of these. This script draws many such boxes, each with a known
letter, for training the small classifier in train_initials.py.

python tools/initials/synth_initials.py OUT_DIR [--n 60000] [--size 80] [--fonts DIR ...] [--seed 1]

Writes OUT_DIR/images.npy (N x size x size uint8, black ink on white) and
OUT_DIR/labels.npy (class index into CLASSES) plus classes.json and a few
sample sheets. Nothing here comes from a real book.

Classes: the 22 letters, the Yiddish double letters װ and ײ, and "none"
(an ornament, fleuron or empty patterned box with no letter in it).
Fonts: every .ttf/.otf under --fonts (default: culmus, Noto Hebrew and
fonts/ next to this script) that has all 22 letters.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
CLASSES = list(LETTERS) + ["װ", "ײ", "none"]
CANVAS = 192
SNIPPET_WORDS = ("שמחה היא לנו בגמרא של תורה כאשר זכינו להגיש לקהל את הספר השני מסדרת "
                 "דברי תורה יקרים אודות מצות חתן וכלה ועבודת הסובבים מצוה בעולם בשנה "
                 "בנפש אשר נלקטו ונערכו מתוך שיחות לחתנים ולמחותנים בימי שמחתם").split()


SERIF = ("FrankRuehl", "FrankRuhl", "David", "Keter", "Shofar", "Stam", "NotoSerifHebrew", "Bellefair",
         "Tinos", "SuezOne", "BonaNova", "Taamey", "Mekorot", "NotoRashi")


def pick_font(rng, fonts):
    """Square serif book faces six times as often as sans and display faces."""
    w = [6 if any(k in Path(f).name for k in SERIF) else 1 for f in fonts]
    return rng.choices(fonts, weights=w)[0]


# letters that decorated faces make look alike: drawn more often so the
# classifier learns the small differences (ד/ר: the corner at top right)
CONFUSABLE = "דרהחתבכוזיגנסטמצע"


def find_fonts(dirs):
    from fontTools.ttLib import TTFont
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("**/*")):
            if p.suffix.lower() not in (".ttf", ".otf") or "Solitreo" in p.name:
                continue
            try:
                cmap = TTFont(str(p), fontNumber=0, lazy=True).getBestCmap()
            except Exception:
                continue
            if all(ord(c) in cmap for c in LETTERS):
                out.append(str(p))
    return out


# ---------------------------------------------------------------- grounds
def floral(rng, w, h, density, scale=1.0):
    """A woodcut-like floral ground: vines, leaves, spirals and dots in
    black on white. scale < 1 gives finer work."""
    if scale != 1.0:
        g = floral(rng, int(w / scale), int(h / scale), density)
        return np.asarray(Image.fromarray(g).resize((w, h), Image.BILINEAR))
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    n = int(density * w * h / 220)
    for _ in range(n):
        kind = rng.random()
        x, y = rng.uniform(-10, w + 10), rng.uniform(-10, h + 10)
        if kind < 0.35:      # leaf
            L = rng.uniform(6, 22)
            a = rng.uniform(0, math.pi)
            wd = L * rng.uniform(0.25, 0.5)
            pts = []
            for t in np.linspace(0, 2 * math.pi, 14):
                px, py = L * math.cos(t) / 2, wd * math.sin(t) / 2
                pts.append((x + px * math.cos(a) - py * math.sin(a), y + px * math.sin(a) + py * math.cos(a)))
            d.polygon(pts, fill=0)
            if rng.random() < 0.5:
                d.line([pts[0], pts[7]], fill=255, width=1)
        elif kind < 0.65:    # vine (curved stroke)
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(8, 30)
            pts = [(x + r * math.cos(a + t), y + r * math.sin(a + t) * rng.uniform(0.6, 1.0))
                   for t in np.linspace(0, rng.uniform(1.5, 3.5), 12)]
            d.line(pts, fill=0, width=rng.randint(1, 4))
        elif kind < 0.8:     # spiral
            pts = []
            r0 = rng.uniform(5, 14)
            for t in np.linspace(0, 4 * math.pi, 30):
                r = r0 * (1 - t / (4.5 * math.pi))
                pts.append((x + r * math.cos(t), y + r * math.sin(t)))
            d.line(pts, fill=0, width=rng.randint(1, 3))
        elif kind < 0.92:    # dot / berry
            r = rng.uniform(1.5, 5)
            d.ellipse([x - r, y - r, x + r, y + r], fill=0)
        else:                # flower
            r = rng.uniform(4, 9)
            for k in range(5):
                t = k * 2 * math.pi / 5
                cx, cy = x + r * math.cos(t), y + r * math.sin(t)
                d.ellipse([cx - r / 2, cy - r / 2, cx + r / 2, cy + r / 2], fill=0)
            d.ellipse([x - r / 3, y - r / 3, x + r / 3, y + r / 3], fill=255)
    return np.array(im)


def lattice(rng, w, h):
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    step = rng.randint(5, 14)
    lw = rng.randint(1, 3)
    kind = rng.choice(["diag", "cross", "hlines", "vlines", "dots", "checker", "scales"])
    if kind in ("diag", "cross"):
        for k in range(-h, w + h, step):
            d.line([(k, 0), (k + h, h)], fill=0, width=lw)
            if kind == "cross":
                d.line([(k + h, 0), (k, h)], fill=0, width=lw)
    elif kind == "hlines":
        for y in range(0, h, step):
            d.line([(0, y), (w, y)], fill=0, width=lw)
    elif kind == "vlines":
        for x in range(0, w, step):
            d.line([(x, 0), (x, h)], fill=0, width=lw)
    elif kind == "dots":
        r = max(1, step // 4)
        for y in range(0, h, step):
            for x in range((y // step % 2) * step // 2, w, step):
                d.ellipse([x - r, y - r, x + r, y + r], fill=0)
    elif kind == "checker":
        for y in range(0, h, step):
            for x in range(0, w, step):
                if (x // step + y // step) % 2:
                    d.rectangle([x, y, x + step - 1, y + step - 1], fill=0)
    else:
        for y in range(0, h + step, step):
            for x in range((y // step % 2) * step // 2 - step, w + step, step):
                d.arc([x - step / 2, y - step / 2, x + step / 2, y + step / 2], 0, 180, fill=0, width=lw)
    return np.array(im)


def woodcut(rng, w, h):
    """Dense floral ground as in printers' woodcut initials: about half
    black, blobby (blurred and thresholded)."""
    g = floral(rng, w, h, rng.uniform(1.8, 3.5), scale=rng.choice([1.0, 0.7, 0.5]))
    im = Image.fromarray(g).filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    a = np.asarray(im)
    return np.where(a < rng.uniform(110, 165), 0, 255).astype(np.uint8)


def scene(rng, w, h):
    """A woodcut picture behind the letter (Haggadah and siddur initials):
    hatched sky and floor, walls, windows, tables, standing figures."""
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    step = rng.randint(3, 6)
    for y in range(0, h, step):                      # hatched ground / wall
        if rng.random() < 0.85:
            d.line([(0, y), (w, y)], fill=0, width=1)
    for _ in range(rng.randint(2, 6)):               # white areas: windows, walls, sky
        x0, y0 = rng.randint(0, w - 20), rng.randint(0, h - 20)
        x1, y1 = x0 + rng.randint(15, w // 2), y0 + rng.randint(15, h // 2)
        d.rectangle([x0, y0, x1, y1], fill=255, outline=0, width=rng.randint(1, 2))
        if rng.random() < 0.5:                        # window bars
            for xx in range(x0, x1, rng.randint(6, 12)):
                d.line([(xx, y0), (xx, y1)], fill=0, width=1)
    for _ in range(rng.randint(1, 4)):               # figures: head, body, limbs
        cx, cy = rng.randint(15, w - 15), rng.randint(h // 3, h - 20)
        r = rng.randint(5, 10)
        d.ellipse([cx - r, cy - 4 * r, cx + r, cy - 2 * r], fill=255, outline=0, width=2)
        d.polygon([(cx - 2 * r, cy + 3 * r), (cx + 2 * r, cy + 3 * r), (cx + r, cy - 2 * r), (cx - r, cy - 2 * r)],
                  fill=rng.choice([0, 255, 128]), outline=0)
        for _ in range(2):
            d.line([(cx, cy - r), (cx + rng.randint(-3, 3) * r, cy + rng.randint(-2, 2) * r)], fill=0, width=2)
    if rng.random() < 0.5:                           # a table
        ty = rng.randint(h // 2, h - 15)
        d.rectangle([rng.randint(0, w // 3), ty, rng.randint(2 * w // 3, w), ty + rng.randint(3, 8)], fill=0)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8))))
    return np.where(a < 140, 0, 255).astype(np.uint8)


def ground(rng, w, h, dense=False):
    r = rng.random()
    if dense and r < 0.7:
        return woodcut(rng, w, h)
    if r < 0.5:
        return floral(rng, w, h, rng.uniform(0.6, 2.0))
    if r < 0.75:
        return lattice(rng, w, h)
    if r < 0.85:
        g = np.full((h, w), 255, np.uint8)
        g[:] = rng.randint(150, 225)          # flat grey (shaded box)
        return g
    return np.full((h, w), 255, np.uint8)     # plain


# ---------------------------------------------------------------- letter
def letter_mask(rng, ch, font_path, box):
    """Mask (bool, CANVAS x CANVAS) of one letter (or a Yiddish double
    letter) set at a font size where a full-height letter fills about `box`
    of the canvas. Letters keep their own height and baseline (a י is small
    and high, a ק or ל reaches below or above), as in a real drop cap; the
    position is jittered, more often upward (ornament below the letter)."""
    try:
        f = ImageFont.truetype(font_path, 100)
    except OSError:
        return None
    # scale from the font's own ב (a full-height letter, no ascender/descender)
    bb = f.getbbox("ב", anchor="ls")
    ref = max(1, bb[3] - bb[1])
    size = max(8, int(100 * CANVAS * box * 0.75 / ref))
    f = ImageFont.truetype(font_path, size)
    im = Image.new("L", (CANVAS * 2, CANVAS * 2), 0)
    d = ImageDraw.Draw(im)
    bx, by = CANVAS, CANVAS
    if ch in ("װ", "ײ"):
        base = "ו" if ch == "װ" else "י"
        w1 = f.getlength(base)
        d.text((bx - w1, by), base, font=f, fill=255, anchor="ls")
        d.text((bx - w1 + w1 * rng.uniform(0.85, 1.05), by), base, font=f, fill=255, anchor="ls")
    else:
        d.text((bx, by), ch, font=f, fill=255, anchor="ms")
    if rng.random() < 0.3:      # heavier strokes (woodcut and old type)
        im = im.filter(ImageFilter.MaxFilter(3 if size < 150 else 5))
    a = np.array(im) > 127
    ys, xs = np.nonzero(a)
    if len(ys) < 20:
        return None
    # the box a full-height letter would occupy, around the baseline
    full = CANVAS * box * 0.75
    cx = (xs.min() + xs.max()) / 2
    top = by - full
    shift_y = int(CANVAS / 2 - (top + full / 2) + rng.gauss(-0.06, 0.08) * CANVAS)
    shift_x = int(CANVAS / 2 - cx + rng.gauss(0, 0.06) * CANVAS)
    ys2, xs2 = ys + shift_y, xs + shift_x
    if ys2.min() < 0 or xs2.min() < 0 or ys2.max() >= CANVAS or xs2.max() >= CANVAS:
        keep = (ys2 >= 0) & (xs2 >= 0) & (ys2 < CANVAS) & (xs2 < CANVAS)
        if keep.mean() < 0.97:
            return None
        ys2, xs2 = ys2[keep], xs2[keep]
    out = np.zeros((CANVAS, CANVAS), bool)
    out[ys2, xs2] = True
    return out


def dilate(m, r):
    if r <= 0:
        return m
    im = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))
    return np.array(im) > 127


def erode(m, r):
    if r <= 0:
        return m
    im = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(2 * r + 1))
    return np.array(im) > 127


def fleuron(rng):
    """A 'none' centrepiece: a flower, star or knot, no letter."""
    im = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(im)
    c = CANVAS / 2
    k = rng.choice([4, 5, 6, 8])
    R = rng.uniform(25, 55)
    for i in range(k):
        t = i * 2 * math.pi / k
        x, y = c + R * 0.55 * math.cos(t), c + R * 0.55 * math.sin(t)
        r = R * rng.uniform(0.3, 0.5)
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    if rng.random() < 0.5:
        d.ellipse([c - R * 0.25, c - R * 0.25, c + R * 0.25, c + R * 0.25], fill=0)
    return np.array(im) > 127


# ---------------------------------------------------------------- compose
def frame(rng, a, inset):
    """Ruled frame around the box: single, double, thick+thin, or none."""
    h, w = a.shape
    kind = rng.choice(["none", "single", "double", "thickthin", "single", "double"])
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    if kind != "none":
        lw = rng.randint(1, 4)
        d.rectangle([inset, inset, w - 1 - inset, h - 1 - inset], outline=0, width=lw)
        if kind in ("double", "thickthin"):
            g = rng.randint(3, 7)
            d.rectangle([inset + g + lw, inset + g + lw, w - 1 - inset - g - lw, h - 1 - inset - g - lw],
                        outline=0, width=rng.randint(1, 2) if kind == "double" else rng.randint(3, 5))
    return np.array(im)


def render(rng, cls, fonts, style=None):
    ch = CLASSES[cls]
    style = style or rng.choices(["halo", "inverse", "outline", "plain", "shadow", "hatched", "medallion", "bare", "slab"],
                        weights=[30, 12, 10, 12, 8, 8, 8, 12, 30])[0]
    box = rng.uniform(0.6, 0.85) if style in ("bare", "slab") else rng.uniform(0.48, 0.72)
    if ch == "none":
        m = fleuron(rng) if rng.random() < 0.6 else np.zeros((CANVAS, CANVAS), bool)
    else:
        m = None
        for _ in range(4):
            m = letter_mask(rng, ch, pick_font(rng, fonts), box)
            if m is not None:
                break
        if m is None:
            return None
    bg = ground(rng, CANVAS, CANVAS, dense=style == "halo") if style in ("halo", "outline", "hatched", "shadow", "medallion", "plain") \
        else np.full((CANVAS, CANVAS), 255, np.uint8)
    if style == "plain" and rng.random() < 0.6:
        bg[:] = 255
    a = bg.copy()
    if style == "halo":
        a[dilate(m, rng.choice([2, 3, 4, 5, 7, 9]))] = 255
        a[m] = 0
    elif style == "inverse":
        a[:] = rng.randint(0, 70)
        if rng.random() < 0.4:                     # faint pattern in the dark box
            p = floral(rng, CANVAS, CANVAS, 0.8) < 128
            a[p] = rng.randint(90, 160)
        a[dilate(m, rng.randint(0, 2))] = 255
    elif style == "outline":
        r = rng.randint(2, 6)
        a[dilate(m, r)] = 255
        ring = dilate(m, rng.randint(1, 3)) & ~erode(m, rng.randint(1, 3))
        a[ring] = 0
    elif style == "plain":
        a[dilate(m, rng.randint(2, 6))] = 255
        a[m] = 0
    elif style == "shadow":
        dx, dy = rng.randint(2, 7) * rng.choice([-1, 1]), rng.randint(2, 7)
        sh = np.roll(np.roll(m, dy, 0), dx, 1)
        a[dilate(m | sh, 3)] = 255
        a[sh] = rng.randint(80, 160)
        a[m] = 0 if rng.random() < 0.6 else 255
        if m.any() and a[m].mean() > 200:
            ring = dilate(m, 1) & ~m
            a[ring] = 0
    elif style == "hatched":
        a[dilate(m, rng.randint(3, 7))] = 255
        step = rng.randint(3, 6)
        yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
        lines = ((yy + (xx if rng.random() < 0.5 else 0)) % step) < max(1, step // 2)
        a[m & lines] = 0
        ring = dilate(m, 1) & ~erode(m, 1)
        a[ring] = 0
    elif style == "medallion":
        a[:] = 255
        c = CANVAS / 2
        R = CANVAS * rng.uniform(0.38, 0.47)
        yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
        ry = R * rng.uniform(1.0, 1.25)
        disk = ((xx - c) / R) ** 2 + ((yy - c) / ry) ** 2 <= 1
        a[disk] = bg[disk]
        a[disk & ~(((xx - c) / (R - 4)) ** 2 + ((yy - c) / (ry - 4)) ** 2 <= 1)] = 0
        a[dilate(m, rng.randint(3, 7))] = 255
        a[m] = 0
    elif style == "slab":
        # a white letter cut in relief: black outline, a dark 3-D side, often
        # a slab base under it, standing on a scene or a dense woodcut
        a = scene(rng, CANVAS, CANVAS) if rng.random() < 0.6 else woodcut(rng, CANVAS, CANVAS)
        m = dilate(m, rng.randint(1, 4))              # relief letters are cut bold
        depth = rng.randint(3, 9)
        dx, dy = rng.choice([-1, 1]) * depth, depth
        side = np.zeros_like(m)
        for k in range(1, depth + 1):
            side |= np.roll(np.roll(m, round(dy * k / depth), 0), round(dx * k / depth), 1)
        ys, xs = np.nonzero(m)
        if rng.random() < 0.7 and len(ys):            # slab base under the letter
            yb = ys.max() + rng.randint(2, 8)
            x0, x1 = xs.min() - rng.randint(0, 15), xs.max() + rng.randint(0, 15)
            th = rng.randint(8, 18)
            sk = rng.randint(6, 18) * rng.choice([-1, 1])
            base = Image.new("L", (CANVAS, CANVAS), 0)
            ImageDraw.Draw(base).polygon([(x0 + sk, yb), (x1 + sk, yb), (x1, yb + th), (x0, yb + th)], fill=255)
            bm = np.asarray(base) > 127
            a[dilate(bm, 1)] = 0
            a[bm] = 255
        a[dilate(m | side, 1)] = 0
        a[side & ~m] = 0 if rng.random() < 0.6 else 110
        a[m] = 255
        a[dilate(m, 1) & ~m] = 0
    else:  # bare: a big fancy letter alone, maybe with a few flourishes
        a[m] = 0
        if rng.random() < 0.5:
            fl = floral(rng, CANVAS, CANVAS, 0.15) < 128
            a[fl & ~dilate(m, 3)] = 0
    if style not in ("bare", "medallion"):
        a = frame(rng, a, rng.randint(0, 8))
    return a


def neighbours(rng, a, fonts):
    """Bits of the text beside a drop cap that a loose crop catches."""
    if rng.random() > 0.35:
        return a
    big = np.full((CANVAS, int(CANVAS * 1.6)), 255, np.uint8)
    big[:, -CANVAS:] = a
    im = Image.fromarray(big)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(rng.choice(fonts), rng.randint(16, 26))
    y = rng.randint(10, 30)
    while y < CANVAS:
        txt = " ".join(rng.choice(SNIPPET_WORDS) for _ in range(4))
        d.text((int(CANVAS * 0.6) - 4, y), txt, font=f, fill=0, anchor="rs", direction="rtl")
        y += rng.randint(28, 40)
    big = np.array(im)
    x0 = rng.randint(int(CANVAS * 0.4), int(CANVAS * 0.6))
    return big[:, x0:x0 + CANVAS]


def degrade(rng, a, size):
    im = Image.fromarray(a)
    # crop jitter: loose or tight crop around the box
    pad = rng.randint(-10, 18)
    if pad > 0:
        im2 = Image.new("L", (CANVAS + 2 * pad, CANVAS + 2 * pad), 255)
        im2.paste(im, (pad, pad))
        im = im2
    elif pad < 0:
        im = im.crop((-pad, -pad, CANVAS + pad, CANVAS + pad))
    # aspect: drop-cap boxes are often taller than wide
    w, h = im.size
    if rng.random() < 0.7:
        im = im.resize((int(w * rng.uniform(0.4 if rng.random() < 0.2 else 0.65, 1.0)), h), Image.BILINEAR)
    im = im.rotate(rng.uniform(-3, 3), resample=Image.BILINEAR, fillcolor=255, expand=False)
    # print resolution: drop caps are 40-130 px high in a phone scan
    lo = rng.randint(36, 120)
    im = im.resize((max(8, lo * im.size[0] // im.size[1]), lo), Image.BILINEAR)
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.2)))
    arr = np.asarray(im).astype(np.int16)
    # ink spread / loss (woodcut and offset printing)
    r = rng.random()
    if r < 0.15:
        arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.MinFilter(3))).astype(np.int16)
    elif r < 0.25:
        arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.MaxFilter(3))).astype(np.int16)
    # paper tone, contrast, uneven light, noise
    paper = rng.randint(180, 255)
    ink = rng.randint(0, 80)
    arr = ink + (arr / 255.0) * (paper - ink)
    gy = np.linspace(-1, 1, arr.shape[0])[:, None] * rng.uniform(-20, 20)
    gx = np.linspace(-1, 1, arr.shape[1])[None, :] * rng.uniform(-20, 20)
    arr = arr + gy + gx + rng.gauss(0, 1) * np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 12), arr.shape)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if lo >= 50 and rng.random() < 0.3:      # nearly binarised (high-contrast phone scans)
        t = np.asarray(im).astype(np.float32)
        thr = (t.min() + t.max()) / 2
        im = Image.fromarray(np.where(t < thr, rng.randint(0, 60), rng.randint(200, 255)).astype(np.uint8))
    if rng.random() < 0.5:
        import io
        b = io.BytesIO()
        im.save(b, "JPEG", quality=rng.randint(30, 90))
        im = Image.open(b).convert("L")
    return to_input(np.asarray(im), size)


def to_input(gray, size):
    """The model's input: the crop scaled to fit size x size (aspect kept),
    centred on white, min-max stretched. The engine calls this too."""
    g = np.asarray(gray, np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(1.0, hi - lo) * 255, 0, 255).astype(np.uint8)
    h, w = g.shape
    s = size / max(h, w)
    im = Image.fromarray(g).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    out = Image.new("L", (size, size), 255)
    out.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return np.asarray(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fonts", nargs="*", default=None)
    ap.add_argument("--hold-out-fonts", type=float, default=0.0,
                    help="share of font families kept out (written to OUT/heldout_fonts.json)")
    ap.add_argument("--confusable", type=float, default=0.0,
                    help="share of samples drawn from look-alike letters (CONFUSABLE)")
    ap.add_argument("--only-families", help="JSON list of font families to use (a held-out validation set)")
    a = ap.parse_args(argv)
    here = Path(__file__).parent
    dirs = a.fonts or ["/usr/share/fonts/truetype/culmus", "/usr/share/fonts/truetype/noto", str(here / "fonts")]
    fonts = find_fonts([d for d in dirs if os.path.isdir(d)])
    if not fonts:
        sys.exit("no Hebrew fonts found")
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    fam = lambda f: Path(f).stem.split("-")[0].split("[")[0]  # noqa: E731
    if a.only_families:
        keep = set(json.loads(Path(a.only_families).read_text(encoding="utf-8")))
        fonts = [f for f in fonts if fam(f) in keep]
    if a.hold_out_fonts:
        fams = sorted({Path(f).stem.split("-")[0].split("[")[0] for f in fonts})
        random.Random(0).shuffle(fams)
        held = set(fams[:max(1, int(len(fams) * a.hold_out_fonts))])
        fonts = [f for f in fonts if Path(f).stem.split("-")[0].split("[")[0] not in held]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.hold_out_fonts:
        (out / "heldout_fonts.json").write_text(json.dumps(sorted(held), ensure_ascii=False), encoding="utf-8")
    X = np.zeros((a.n, a.size, a.size), np.uint8)
    Y = np.zeros(a.n, np.int64)
    i = 0
    while i < a.n:
        if rng.random() < a.confusable:
            cls = CLASSES.index(rng.choice(CONFUSABLE))
        else:
            cls = i % len(CLASSES) if rng.random() < 0.9 else len(CLASSES) - 1
        img = render(rng, cls, fonts)
        if img is None:
            continue
        img = neighbours(rng, img, fonts)
        X[i] = degrade(rng, img, a.size)
        Y[i] = cls
        i += 1
        if i % 5000 == 0:
            print(i, flush=True)
    np.save(out / "images.npy", X)
    np.save(out / "labels.npy", Y)
    (out / "classes.json").write_text(json.dumps(CLASSES, ensure_ascii=False), encoding="utf-8")
    (out / "fonts.json").write_text(json.dumps(fonts, ensure_ascii=False, indent=0), encoding="utf-8")
    sheet = np.vstack([np.hstack(list(X[r * 12:(r + 1) * 12])) for r in range(8)])
    Image.fromarray(sheet).save(out / "sample.png")
    print("wrote", a.n, "images,", len(fonts), "fonts")


if __name__ == "__main__":
    main()
