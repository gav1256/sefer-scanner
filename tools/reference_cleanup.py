"""Desktop reference for the Sefer Scanner cleanup (Python, numpy + OpenCV).

The iPhone app (SeferScanner/Processing) is a Swift port of these steps. Use this
to try changes on photos quickly before porting them:

    pip install numpy opencv-python-headless pillow
    python tools/reference_cleanup.py photo1.jpg photo2.jpg   # writes out/<name>_N.jpg

Keep test photos out of this repository (it is public).
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

def gray(a): return (0.299*a[...,0]+0.587*a[...,1]+0.114*a[...,2])

def profile_score(ink):
    p = ink.sum(1).astype(float); return float(np.square(np.diff(p)).sum())

def quarter_turn(rgb):
    """0 or 90: which orientation gives sharper row profile."""
    g = gray(cv2.resize(rgb, None, fx=800/max(rgb.shape[:2]), fy=800/max(rgb.shape[:2])))
    ink = g < np.median(g) - 40
    return 0 if profile_score(ink) >= profile_score(ink.T) else 90

def lighting(rgb, glare=True, cell_div=40):
    """Per-cell paper (P) and ink (D) levels -> illumination a and additive glare b."""
    H, W = rgb.shape[:2]
    s = 1200 / max(H, W)
    sm = cv2.resize(rgb, (int(W*s), int(H*s)), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    h, w = sm.shape[:2]
    L = gray(sm)
    cs = max(h, w) / cell_div
    ny, nx = max(2, round(h/cs)), max(2, round(w/cs))
    MED = np.zeros((ny, nx)); P = np.zeros((ny, nx)); D = np.zeros((ny, nx)); Prgb = np.zeros((ny, nx, 3))
    for j in range(ny):
        for i in range(nx):
            y0,y1 = j*h//ny,(j+1)*h//ny; x0,x1 = i*w//nx,(i+1)*w//nx
            c = L[y0:y1, x0:x1].ravel()
            p = np.percentile(c, 90); P[j,i] = p; D[j,i] = np.percentile(c, 3)
            sel = c >= np.percentile(c, 80)
            MED[j,i] = np.median(c)
            Prgb[j,i] = sm[y0:y1, x0:x1].reshape(-1,3)[sel].mean(0)
    # paper cells: not much darker than their neighbourhood (photos, dark objects)
    good = np.ones_like(P, bool)
    for _ in range(2):
        for j in range(ny):
            for i in range(nx):
                nb = P[max(0,j-2):j+3, max(0,i-2):i+3][good[max(0,j-2):j+3, max(0,i-2):i+3]]
                ref = np.median(nb) if len(nb) else P[j,i]
                good[j,i] = P[j,i] >= 0.72*ref
        chrom = Prgb / np.maximum(Prgb.sum(-1, keepdims=True), 1e-3)
        ref = np.median(chrom[good], 0)
        good &= np.abs(chrom - ref).max(-1) < 0.035
        good &= MED >= 0.82 * P
    def fill(M):
        M = M.copy(); ok = good.copy()
        if not ok.any(): return M
        while not ok.all():
            nm = M.copy(); nok = ok.copy()
            for j in range(ny):
                for i in range(nx):
                    if ok[j,i]: continue
                    sl = (slice(max(0,j-1),j+2), slice(max(0,i-1),i+2))
                    if ok[sl].any():
                        nm[j,i] = M[sl][ok[sl]].mean(0); nok[j,i] = True
            M, ok = nm, nok
        return M
    Pf = fill(P); Prgbf = fill(Prgb)
    b = np.zeros_like(P)
    COV = np.zeros_like(P); D1 = np.zeros_like(P)
    for j in range(ny):
        for i in range(nx):
            y0,y1 = j*h//ny,(j+1)*h//ny; x0,x1 = i*w//nx,(i+1)*w//nx
            c = L[y0:y1, x0:x1]
            COV[j,i] = (c < 0.7*P[j,i]).mean(); D1[j,i] = np.percentile(c, 1)
    ink = good & (COV > 0.04)
    if glare and ink.sum() > 12:
        jj, ii = np.nonzero(ink)
        u = ii/(nx-1)*2-1; v = jj/(ny-1)*2-1
        A = np.stack([np.ones_like(u), u, v, u*u, u*v, v*v], -1); y = D1[ink]
        wt = np.ones(len(y))
        for _ in range(5):
            c, *_ = np.linalg.lstsq(A*wt[:,None], y*wt, rcond=None)
            res = y - A@c; sig = 1.4826*np.median(np.abs(res))+1e-4
            wt = np.where(res > 2*sig, 0.05, 1/np.maximum(1, np.abs(res)/(2.5*sig)))
        J, I = np.mgrid[0:ny, 0:nx]
        U = I/(nx-1)*2-1; V = J/(ny-1)*2-1
        trend = c[0]+c[1]*U+c[2]*V+c[3]*U*U+c[4]*U*V+c[5]*V*V
        R = np.where(ink, D1 - trend, np.nan)
        # spatially coherent bump: mean of residuals over 3x3 ink neighbours
        Rs = np.zeros_like(P)
        for j in range(ny):
            for i in range(nx):
                blk = R[max(0,j-1):j+2, max(0,i-1):i+2]; blk = blk[~np.isnan(blk)]
                Rs[j,i] = blk.mean() if len(blk) >= 3 else 0
        k = float(np.median(trend[ink]))
        thr = max(0.10, 4*sig)
        gl = Rs > thr
        bb = np.where(gl, np.clip(Rs/(1-k), 0, 0.8), 0)
        print('   glare cells %d  sig %.3f k %.2f' % (gl.sum(), sig, k))
        b = cv2.GaussianBlur(bb.astype(np.float32), (5,5), 0)
    # smooth maps, upscale to full size
    def up(M):
        M = cv2.GaussianBlur(M.astype(np.float32), (3,3), 0)
        return cv2.resize(M, (W, H), interpolation=cv2.INTER_CUBIC)
    Bf = up(b)[...,None]
    A = np.maximum(up(Prgbf) - Bf, 0.15)
    out = (rgb.astype(np.float32)/255 - Bf) / A
    fig = cv2.resize(cv2.GaussianBlur((~good).astype(np.float32),(3,3),0), (W,H), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0, 1), dict(fig=fig, P=P, D=D, b=b, good=good)

def tone(x):
    # whiten paper, keep greys: smoothstep-ish curve
    pts_x = np.array([0, .25, .5, .75, .9, 1.0]); pts_y = np.array([0, .17, .43, .74, 1, 1])
    return np.interp(x, pts_x, pts_y)

def find_gutter(L):
    w0 = 800; h0 = max(1, int(w0*L.shape[0]/L.shape[1]))
    g = cv2.resize(L, (w0, h0))
    h, w = g.shape
    body = g[int(h*.08):int(h*.92)]
    ink = (body < 0.55).mean(0)
    sm = np.convolve(ink, np.ones(9)/9, 'same')
    lo, hi = int(w*.35), int(w*.65)
    empty = sm[lo:hi] <= 0.02
    runs, start = [], None
    for i, e in enumerate(list(empty)+[False]):
        if e and start is None: start = i
        elif not e and start is not None:
            runs.append((i-start, -abs((start+i)/2+lo-w/2), start, i)); start = None
    if not runs: return None
    _,_,a,b = max(runs); x = lo+(a+b)//2
    left, right = sm[int(w*.05):x-10], sm[x+10:int(w*.95)]
    if left.max() < .05 or right.max() < .05: return None
    return int(x*L.shape[1]/w)

def components(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return n, lab, st

def text_lines(L):
    m = (L < 0.63).astype(np.uint8)
    H, W = m.shape
    n, lab, st = components(m)
    hs = st[1:,3][(st[1:,3] > 3) & (st[1:,3] < H/20)]
    if len(hs) < 50: return None
    xh = float(np.median(hs))
    ws = st[1:,2][(st[1:,3] > 0.6*xh) & (st[1:,3] < 1.6*xh) & (st[1:,2] < 3*xh)]
    sm = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh*2.5)|1, 1)))
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh)|1, max(1,int(xh*.4)))))
    n, lab, st = components(sm)
    xs, ys, ds = [], [], []
    step = max(4, int(xh))
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w < 12*xh or h > 3.2*xh or h < .5*xh: continue
        sub = lab[y:y+h, x:x+w] == i
        cols = np.arange(0, w, step); cy = []
        for c in cols:
            r = np.nonzero(sub[:, c:c+step].any(1))[0]
            cy.append((r[0]+r[-1])/2+y if len(r) else np.nan)
        cy = np.array(cy); ok = ~np.isnan(cy)
        if ok.sum() < 6: continue
        cx, cy = cols[ok]+x+step/2, cy[ok]
        k = min(len(cy)//2*2-1, 7)
        if k >= 3: cy = np.convolve(np.pad(cy, k//2, mode='edge'), np.ones(k)/k, 'valid')
        xs += list(cx); ys += list(cy); ds += list(cy-np.median(cy))
    if len(xs) < 40: return None
    return np.array(xs), np.array(ys), np.array(ds), xh

def basis(x, y, W, H, dx=5, dy=3):
    u, v = x/W*2-1, y/H*2-1
    return np.stack([u**i * v**j for i in range(dx+1) for j in range(dy+1)], -1)

def letter_widths(L, xh):
    """median letter width per x-bin -> horizontal compression profile"""
    m = (L < 0.63).astype(np.uint8)
    n, lab, st = components(m)
    H, W = m.shape
    sel = (st[1:,3] > .7*xh) & (st[1:,3] < 1.5*xh) & (st[1:,2] > .25*xh) & (st[1:,2] < 2*xh)
    cx = st[1:,0][sel] + st[1:,2][sel]/2; ww = st[1:,2][sel].astype(float)
    return cx, ww

def dewarp(rgb, L, min_curl=0.25, hstretch=True, spine=None):
    H, W = L.shape
    s = text_lines(L)
    if s is None: return rgb, 0, None
    x, y, d, xh = s
    A = basis(x, y, W, H); w = np.ones(len(d))
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A*w[:,None], d*w, rcond=None)
        r = d - A@coef; sig = 1.4826*np.median(np.abs(r))+1e-6
        w = 1/np.maximum(1, np.abs(r)/(2.5*sig))
    curl = float(np.percentile(np.abs(A@coef), 95))/xh
    gy, gx = np.mgrid[0:H:8, 0:W:8]
    f = (basis(gx.ravel().astype(float), gy.ravel().astype(float), W, H)@coef).reshape(gx.shape)
    f = np.clip(f, -3*xh, 3*xh)
    f = cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    if curl < min_curl: f[:] = 0
    mx = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    prof = None
    if hstretch:
        cx, ww = letter_widths(L, xh)
        nb = 12; edges = np.linspace(0, W, nb+1); med = []
        for i in range(nb):
            sel = (cx >= edges[i]) & (cx < edges[i+1])
            med.append(np.median(ww[sel]) if sel.sum() >= 40 else np.nan)
        med = np.array(med); ok = ~np.isnan(med)
        if spine and ok.sum() >= 8:
            centres = (edges[:-1]+edges[1:])/2
            t = centres/W if spine == 'right' else 1 - centres/W
            ref = np.median(med[ok][t[ok] < 0.6]) if (t[ok] < 0.6).sum() >= 3 else np.nan
            c = med/ref
            # model: c = 1 - k t^3  (compression grows towards the spine)
            T = t[ok]**3; k = float(np.clip(((1-c[ok])*T).sum()/(T*T).sum(), 0, 0.45))
            resid = np.sqrt(np.mean((1 - k*T - c[ok])**2))
            if k > 0.12 and resid < 0.12:
                tt = np.arange(W)/W; tt = tt if spine == 'right' else 1 - tt
                cc = 1 - k*tt**3
                xp = np.concatenate([[0], np.cumsum(1/cc)])[:-1]
                Wn = int(xp[-1]); src = np.interp(np.arange(Wn), xp, np.arange(W))
                prof = (k, resid, Wn)
                mx = np.tile(src.astype(np.float32), (H, 1))
                f = f[:, np.clip(src.round().astype(int), 0, W-1)]
                W = Wn
    my = np.arange(H, dtype=np.float32)[:,None] + f
    out = cv2.remap(rgb, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, curl, prof

def skew_angle(L, max_deg=10.0):
    s = 1000/max(L.shape); g = cv2.resize(L, None, fx=s, fy=s)
    ink = (g < 0.6).astype(np.uint8)*255
    best, bs = 0.0, -1
    h, w = ink.shape
    for deg in np.arange(-max_deg, max_deg+0.01, 0.5):
        M = cv2.getRotationMatrix2D((w/2,h/2), deg, 1)
        r = cv2.warpAffine(ink, M, (w,h), flags=cv2.INTER_NEAREST)
        p = r.sum(1).astype(float); sc = float(np.square(np.diff(p)).sum())
        if sc > bs: best, bs = float(deg), sc
    # refine
    for deg in np.arange(best-0.5, best+0.51, 0.1):
        M = cv2.getRotationMatrix2D((w/2,h/2), deg, 1)
        r = cv2.warpAffine(ink, M, (w,h), flags=cv2.INTER_NEAREST)
        p = r.sum(1).astype(float); sc = float(np.square(np.diff(p)).sum())
        if sc > bs: best, bs = float(deg), sc
    return best

def straightness(L):
    t = text_lines(L)
    if t is None: return None
    x, y, d, xh = t
    return float(np.median(np.abs(d)))/xh

def rotate_img(a, deg):
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w/2,h/2), deg, 1)
    return cv2.warpAffine(a, M, (w,h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))

def run(path, rot=None, name=None):
    rgb = np.array(Image.open(path).convert('RGB'))
    if rot is None:
        rot = quarter_turn3(rgb)[0]
    if rot: rgb = np.ascontiguousarray(np.rot90(rgb, -rot//90))
    clean, info = lighting(rgb)
    print(path, 'rot', rot, 'max glare', round(float(info['b'].max()),3), (info['b']>0).mean().round(3), 'paper cells', info['good'].mean().round(2))
    L = gray(clean)
    gx = find_gutter(L)
    parts = [(0,gx),(gx,rgb.shape[1])] if gx else [(0,rgb.shape[1])]
    outs = []
    for x0,x1 in parts:
        half = (clean[:, x0:x1]*255).astype(np.uint8)
        sk = skew_angle(gray(half.astype(np.float32)/255))
        if abs(sk) >= 0.3: half = rotate_img(half, sk)
        before = straightness(gray(half.astype(np.float32)/255))
        dw, curl, prof = dewarp(half, gray(half.astype(np.float32)/255), spine=(None if len(parts)==1 else ('right' if x0==0 else 'left')))
        after = straightness(gray(dw.astype(np.float32)/255)) if dw is not half else before
        if before is not None and after is not None and after > 0.8*before and dw is not half:
            print('   dewarp rejected', round(before,3), round(after,3)); dw = half
        print('  half', x0, x1, 'skew', sk, 'straight', before and round(before,3), after and round(after,3), 'curl', round(curl,2), 'stretch', prof)
        outs.append((tone(dw.astype(np.float32)/255)*255).astype(np.uint8))
        fg = info['fig'][:, x0:x1]
        if dw.shape[:2] == fg.shape: outs.append((fresh(dw.astype(np.float32)/255, fg)*255).astype(np.uint8))
    name = name or path.split('/')[-1].split('.')[0]
    Image.fromarray(rgb).save(f'out/{name}_0in.jpg', quality=85)
    for i,o in enumerate(outs): Image.fromarray(o).save(f'out/{name}_{i+1}.jpg', quality=85)
    return gx


def line_count(m, xh):
    sm = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh*2.5)|1, 1)))
    n, lab, st = components(sm)
    w, h = st[1:,2], st[1:,3]
    return int(((w > 8*xh) & (h < 2.5*xh) & (h > 0.4*xh)).sum())

def quarter_turn2(rgb):
    s = 1600/max(rgb.shape[:2])
    g = gray(cv2.resize(rgb, None, fx=s, fy=s).astype(np.float32)/255)
    k = 41
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((15,15))), (k,k), 0)
    m = ((g/np.maximum(bg,1e-3)) < 0.63).astype(np.uint8)
    n, lab, st = components(m)
    sz = np.maximum(st[1:,2], st[1:,3]); sz = sz[(sz > 3) & (sz < 60)]
    xh = float(np.median(sz)) if len(sz) else 10
    a, b = line_count(m, xh), line_count(np.ascontiguousarray(m.T), xh)
    return (0 if a >= b else 90), a, b

def quarter_turn3(rgb, tile=96):
    s = 1600/max(rgb.shape[:2])
    g = gray(cv2.resize(rgb, None, fx=s, fy=s).astype(np.float32)/255)
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((15,15))), (41,41), 0)
    m = ((g/np.maximum(bg,1e-3)) < 0.63).astype(np.float32)
    H, W = m.shape; vh = vv = 0
    for y in range(0, H-tile, tile//2):
        for x in range(0, W-tile, tile//2):
            t = m[y:y+tile, x:x+tile]; f = t.mean()
            if f < 0.04 or f > 0.35: continue
            r = t.mean(1); c = t.mean(0)
            a, b = r.var(), c.var()
            if a > 1.5*b: vh += 1
            elif b > 1.5*a: vv += 1
    return (0 if vh >= vv else 90), vh, vv


def fresh(x, fig):
    """'Freshly printed' look: pure white paper, black text, colours and pictures kept."""
    L = gray(x)
    sat = x.max(-1) - x.min(-1)
    # white point: paper (>0.82) -> 1; neutral ink darkened with a gamma
    y = np.clip((x - 0.0) / 0.82, 0, 1)
    neutral = np.clip(1 - sat/0.18, 0, 1)[...,None] * (1 - np.clip(fig,0,1))[...,None]
    dark = np.power(y, 1.6)
    y = y*(1-neutral) + dark*neutral
    # sharpen text a little
    blur = cv2.GaussianBlur(y, (0,0), 1.2)
    y = np.clip(y + 0.6*(y - blur)*(1-np.clip(fig,0,1))[...,None], 0, 1)
    return y


def page_region(rgb):
    """Bounding box of the bright, low-saturation paper area (stand-in for Vision's document segmentation)."""
    s = 600/max(rgb.shape[:2])
    sm = cv2.resize(rgb, None, fx=s, fy=s).astype(np.float32)/255
    L = gray(sm); sat = sm.max(-1)-sm.min(-1)
    m = ((L > np.percentile(L, 40)) & (sat < 0.25)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15,15),np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9,9),np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None
    big = [i for i in range(1, n) if st[i,4] > 0.05*m.size]
    if not big or sum(st[i,4] for i in big) < 0.15*m.size: return None
    x0 = min(st[i,0] for i in big); y0 = min(st[i,1] for i in big)
    x1 = max(st[i,0]+st[i,2] for i in big); y1 = max(st[i,1]+st[i,3] for i in big)
    return [int(v/s) for v in (x0,y0,x1,y1)]

def run2(path):
    rgb = np.array(Image.open(path).convert('RGB'))
    r = page_region(rgb)
    print(path, 'region', r)
    if r: rgb = rgb[r[1]:r[3], r[0]:r[2]]
    n = path.split('/')[-1].split('.')[0]
    Image.fromarray(rgb).save('s2/crop_'+n+'.jpg', quality=92)
    run('s2/crop_'+n+'.jpg', rot=0, name='s2_'+n)


if __name__ == '__main__':
    import os
    os.makedirs('out', exist_ok=True)
    os.makedirs('s2', exist_ok=True)
    for p in sys.argv[1:]: run2(p)
