"""Image clean-up that raises OCR accuracy on photographed books, without
changing what the page looks like more than needed.

* normalize(): flattens uneven lighting (shadows, phone-flash hot spots) by
  dividing by a smooth background estimate. Used only for the copy that is
  OCR'd, so the page image itself keeps its colours.
* find_gutter(): finds the fold of a two-page spread, so each page is OCR'd
  on its own (tesseract's page segmentation is much steadier on one page).
* dewarp(): straightens text lines that curve towards the spine. It fits a
  smooth vertical displacement surface to the curvature of the detected text
  lines (the idea behind text-line based dewarping, e.g. Zucker's
  page_dewarp, without its binarised, cropped output) and remaps the colour
  image, so photos and handwriting stay in place relative to the text.
* strip_points(): removes Hebrew vowel points and cantillation marks from a
  crop before OCR. Tesseract's Hebrew model is trained on unpointed text and
  reads pointed verses (pesukim) badly; without the points it reads the
  letters well.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _flat(g: np.ndarray, close: int = 15) -> np.ndarray:
    k = max(31, (min(g.shape) // 30) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    return cv2.divide(g, np.maximum(bg, 1), scale=255)


def normalize(im: Image.Image) -> Image.Image:
    """Grey image with even lighting (white paper, dark ink)."""
    return Image.fromarray(_flat(np.array(im.convert("L"))))


def paper_mask(rgb: np.ndarray) -> np.ndarray:
    """The page itself: the largest bright, unsaturated region, so the table,
    a hand or the next page's edge add no 'text'. All True when unsure."""
    H, W = rgb.shape[:2]
    k = 600 / max(H, W)
    small = cv2.resize(rgb, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (9, 9), 0), cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    # paper in shadow is still paper: compare with the brightest paper, and
    # tell it from a wooden table by its lack of colour
    bright = float(np.percentile(v, 90))
    m = ((v >= 0.55 * bright) & (s < 60)).astype(np.uint8)
    # close over the text (dark) so the page is one piece
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 4)
    if n < 2:
        return np.ones((H, W), bool)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.2 * m.size:
        return np.ones((H, W), bool)
    page = (lab == i).astype(np.uint8)
    # fill holes (pictures on the page)
    cnts, _ = cv2.findContours(page, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page = cv2.drawContours(np.zeros_like(page), cnts, -1, 1, -1)
    page = cv2.erode(page, np.ones((3, 3), np.uint8))
    return cv2.resize(page, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)


def find_gutter(im: Image.Image) -> int | None:
    """x of the fold between the two pages of a spread, or None for a single page.

    The fold is the column, in the middle third of the image, with the least
    text; it only counts as a fold if text lies on both sides of it, and, if
    the blank there is narrow, if a page's width of text lies on both sides
    (the white channel between two text columns of one page is not a fold).
    A portrait page is one page: two pages side by side are always wider
    than tall, and the blank between two columns of one page would
    otherwise pass for a fold (vFlat and scanner pages come one per image).
    """
    # (judged on the paper, not the photo: an open book can lie wide in
    # the middle of an upright phone photo)
    pm = paper_mask(np.array(im.convert("RGB")))
    ys, xs = np.nonzero(pm)
    ph, pw = (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) if len(xs) else (im.height, im.width)
    if ph > 1.1 * pw:
        return None
    w0 = 800
    g = np.array(im.convert("L").resize((w0, max(1, int(w0 * im.height / im.width)))), dtype=np.float32)
    h, w = g.shape
    body = g[int(h * .08):int(h * .92)]
    ink = (body < np.median(body) - 40).mean(0)
    sm = np.convolve(ink, np.ones(9) / 9, "same")
    lo, hi = int(w * .35), int(w * .65)
    # the fold lies in the blank band between the two text blocks: take the
    # middle of the widest run of (nearly) empty columns, nearest the centre
    empty = sm[lo:hi] <= 0.02
    runs, start = [], None
    for i, e in enumerate(list(empty) + [False]):
        if e and start is None:
            start = i
        elif not e and start is not None:
            runs.append((i - start, -abs((start + i) / 2 + lo - w / 2), start, i))
            start = None
    if not runs:
        return None
    _, _, a, b = max(runs)
    x = lo + (a + b) // 2
    left, right = sm[int(w * .05):x - 10], sm[x + 10:int(w * .95)]
    if len(left) == 0 or len(right) == 0 or left.max() < 0.05 or right.max() < 0.05:
        return None
    def block_width(side):
        """Width of the text block next to the blank, up to the next blank
        wider than a usual column gap."""
        idx = np.nonzero(side > 0.02)[0]
        if not len(idx):
            return 0
        width, last = 1, idx[0]
        for i in idx[1:]:
            if i - last > max(8, int(1.6 * (b - a)), int(0.03 * w)):
                break
            width, last = i - idx[0] + 1, i
        return width
    need = 0.25 if b - a < 0.03 * w else 0.06
    if min(block_width(sm[:x - 2][::-1]), block_width(sm[x + 2:])) < need * w:
        return None
    return int(x * im.width / w)


def _text_lines(g: np.ndarray):
    """Sample points (x, y, deviation) along the centre of each long text line."""
    m = (_flat(g) < 160).astype(np.uint8)
    H, W = g.shape
    _, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hs = st[1:, 3][(st[1:, 3] > 3) & (st[1:, 3] < H / 20)]
    if len(hs) < 50:
        return None
    xh = float(np.median(hs))
    sm = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh * 2.5) | 1, 1)))
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh) | 1, max(1, int(xh * .4)))))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm, 8)
    xs, ys, ds = [], [], []
    step = max(4, int(xh))
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w < 12 * xh or h > 3.2 * xh or h < 0.5 * xh:
            continue  # not a text line (word, photo, rule)
        sub = lab[y:y + h, x:x + w] == i
        cols = np.arange(0, w, step)
        cy = []
        for c in cols:
            r = np.nonzero(sub[:, c:c + step].any(1))[0]
            cy.append((r[0] + r[-1]) / 2 + y if len(r) else np.nan)
        cy = np.array(cy)
        ok = ~np.isnan(cy)
        if ok.sum() < 6:
            continue
        cx, cy = cols[ok] + x + step / 2, cy[ok]
        k = min(len(cy) // 2 * 2 - 1, 7)
        if k >= 3:
            cy = np.convolve(np.pad(cy, k // 2, mode="edge"), np.ones(k) / k, "valid")
        xs += list(cx)
        ys += list(cy)
        ds += list(cy - np.median(cy))
    if len(xs) < 40:
        return None
    return np.array(xs), np.array(ys), np.array(ds), xh


def _basis(x, y, W, H, dx=5, dy=3):
    u, v = x / W * 2 - 1, y / H * 2 - 1
    return np.stack([u ** i * v ** j for i in range(dx + 1) for j in range(dy + 1)], -1)


def dewarp(im: Image.Image, min_curl: float = 0.25) -> tuple[Image.Image, float]:
    """Straighten curved text lines. Returns (image, curl) where curl is the
    95th-percentile line displacement in x-heights; pages flatter than
    min_curl are returned unchanged."""
    rgb = np.array(im.convert("RGB"))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    s = _text_lines(g)
    if s is None:
        return im, 0.0
    x, y, d, xh = s
    A = _basis(x, y, W, H)
    w = np.ones(len(d))
    for _ in range(4):  # robust (iteratively reweighted) least squares
        coef, *_ = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)
        r = d - A @ coef
        sig = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1 / np.maximum(1, np.abs(r) / (2.5 * sig))
    curl = float(np.percentile(np.abs(A @ coef), 95)) / xh
    if curl < min_curl:
        return im, curl
    gy, gx = np.mgrid[0:H:8, 0:W:8]
    f = (_basis(gx.ravel().astype(float), gy.ravel().astype(float), W, H) @ coef).reshape(gx.shape)
    f = np.clip(f, -3 * xh, 3 * xh)  # no wild extrapolation outside the text
    f = cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = cv2.remap(rgb, mx, my + f, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out), curl


def strip_points(im: Image.Image) -> Image.Image:
    """Grey crop with small marks (vowel points, cantillation, specks) erased."""
    n = _flat(np.array(im.convert("L")), close=9)
    m = (n < 150).astype(np.uint8)
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hs = st[1:, 3]
    big = hs[hs > 5]
    if len(big) < 5:
        return Image.fromarray(n)
    letter = np.percentile(big, 75)
    small = np.zeros(cnt, bool)
    small[1:] = (st[1:, 3] < 0.38 * letter) & (st[1:, 2] < 0.9 * letter)
    n = n.copy()
    n[small[lab]] = 255
    return Image.fromarray(n)
