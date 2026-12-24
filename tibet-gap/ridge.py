"""ridge.py: a block of the real ground, cut open south to north through Everest (86.93E) and seen from the east, heights stretched.
India is on the left, the plateau on the right; behind the cut face the land runs back west to 70E in perspective."""
from functools import lru_cache
import cv2, numpy as np
from globe import HERE, W, H, A, S, f
BASE, FT, PX = 1360., 800 / 42000, 150.          # screen height of sea level on the cut; pixels a foot; pixels a degree of latitude
Y = lambda ft: BASE - ft * FT
X = lambda la, c: W / 2 + (la - c) * PX
LON = 86.93; N = 420
@lru_cache(None)
def ground():
    z = np.load(f"{HERE}/data/h_tib.npz"); h = z["h"].astype(f) * 3.2808; x0, x1, y0, y1, q = z["box"].astype(float); h = np.maximum(h, 0)
    lo = LON - (np.linspace(0, 1, N) ** 1.35) * 17; la = np.arange(17, 45, 1 / 96); mx, my = np.meshgrid((lo - x0) * q - .5, (y1 - la) * q - .5, indexing="ij"); hs = cv2.GaussianBlur(h, (0, 0), 1.0); g = cv2.remap(hs, mx.astype(f), my.astype(f), cv2.INTER_LINEAR)
    k = np.arange(-6, 7); near = np.stack([np.interp((y1 - la) * q - .5, np.arange(h.shape[0]), h[:, int((LON - x0) * q) + i]) for i in k]); r0 = near.max(0) * .55 + near.mean(0) * .45; r0 = cv2.GaussianBlur(r0[None].astype(f), (0, 0), 2.2)[0]; d = np.abs(la - 27.988); ro = np.interp(la, np.linspace(17, 45, 900), np.random.default_rng(6).normal(0, 900, 900)); r0 = np.maximum(r0, 29032 - d ** .82 * 40000 + ro * np.clip(d / .05, 0, 1)); g[0] = r0     # the grid smooths Everest off: its surveyed height goes back
    for i in range(1, 14): w = (1 - i / 14) ** 1.5; g[i] = np.maximum(g[i], r0 * w + g[i] * (1 - w))
    t = np.load(f"{HERE}/data/ground.npz")["tib"]; c = cv2.remap(t, mx.astype(f), my.astype(f), cv2.INTER_LINEAR).astype(f); return la, lo, g, c
def ground_ft(c, w=.6): la, _, g, _ = ground(); return float(np.median(g[0][(la > c - w) & (la < c + w)]))
def scene(c, warm=0., s=1.5):
    la, lo, g, col = ground(); w, h = int(W * s), int(H * s); u = ((LON - lo) / 17).astype(f); xs = (np.arange(w, dtype=f) + .5) / s; yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    sc = 1 / (1 + 1.15 * u); lat = c + (xs[None] - W / 2) / (PX * sc[:, None]); idx = (lat - la[0]) * 96; ii = np.clip(idx, 0, len(la) - 1.01); i0 = ii.astype(int); fr = ii - i0; row = np.arange(N)[:, None]; G = g[row, i0] * (1 - fr) + g[row, i0 + 1] * fr; YY = (BASE - 330 * (1 - sc[:, None]) - G * FT * sc[:, None]) * s       # rows: slices from the cut going back
    C = np.minimum.accumulate(YY, 0); rows = np.arange(h, dtype=f)
    k = np.clip((yy - .05) / .60, 0, 1); im = np.ones((h, w, 1), f) * (A(11, 13, 32) * (1 - k) ** 1.2 + A(56, 72, 128) * k ** 1.7 + A(196, 128, 96) * np.exp(-((yy - .60) / .085) ** 2) * .62)
    r = np.random.default_rng(4); st = np.zeros((h, w), f); st[(r.random(700) ** 1.5 * h * .42).astype(int), (r.random(700) * w).astype(int)] = r.random(700) ** 4 * 520 + 25; im += cv2.GaussianBlur(st, (0, 0), .8 * s)[..., None]
    first = np.empty((h, w), np.int32)
    for x in range(w): first[:, x] = np.searchsorted(-C[:, x], -rows - .5)
    seen = first < N; q = np.where(seen, first, 0); sl = i0[q, np.arange(w)[None]]; land = col[q, sl]; hz = (S(u[q], .05, 1.05) * .78)[..., None]; land = land * 1.25 * (1 - hz) + A(112, 104, 146) * hz; m = cv2.GaussianBlur(seen.astype(f), (0, 0), .7)[..., None]; im = im * (1 - m) + np.where(seen[..., None], land, im) * m
    top = YY[0][None]; dep = (rows[:, None] - top) / s; face = np.clip(dep * s + .5, 0, 1)[..., None]; ft = (BASE * s - rows[:, None]) / (FT * s); fc = A(25, 31, 62) + A(52, 64, 104) * np.exp(-np.maximum(dep, 0) / 62)[..., None] 
    if warm > 0: hi = S(ft, 9950, 10050)[..., None] * warm; fc = fc * (1 - hi) + (A(150, 74, 44) + A(96, 78, 50) * np.exp(-np.maximum(dep, 0) / 70)[..., None]) * hi
    im = im * (1 - face) + fc * face; rim = np.exp(-((dep - 1.0) / 1.7) ** 2)[..., None]; im += rim * (A(190, 208, 244) * .75 + A(60, 0, -60) * warm * (ft[..., None] > 10000)); im *= 1 - .80 * S(rows[:, None], BASE * s - 40, BASE * s + 260)[..., None]; return cv2.resize(im.astype(f), (W, H), interpolation=cv2.INTER_AREA)
