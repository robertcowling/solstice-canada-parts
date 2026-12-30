"""silk.py: fireworks as a long exposure. Every spark follows one smooth path fixed at the start; nothing is re-rolled between frames, so nothing flickers.
draw(im, shells) with shells = [(x, y, age, radius, colour 0..1, seed)]; age < 0 is the climb."""
import math, numpy as np, cv2
RISE, LIFE = .7, 2.9; CREAM = np.array([1., .95, .86], np.float32)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
def splat(b, x, y, c):
    h, w = b.shape[:2]; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
    for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        X, Y = x0 + dx, y0 + dy; m = (X >= 0) & (X < w) & (Y >= 0) & (Y < h); i = Y[m] * w + X[m]
        for q in range(3): b[..., q] += np.bincount(i, (c[..., q] * k)[m], w * h).reshape(h, w)
def shell(b, a, R, col, seed, cx, cy):
    r = np.random.default_rng(seed); deep = col ** 1.9
    if a < 0:                                                        # the climb: a fine thread of light, slowing as it nears the top
        f = 1 + a / RISE; s = np.linspace(0, .42, 90); g = np.clip(f - s, 0, 1); yy = cy + R * 1.7 * (1 - g) ** 2; xx = cx + R * .07 * np.sin(2.6 * g + seed) * (1 - g)
        splat(b, xx, yy, (CREAM * .55 + col * .45) * ((1 - s / .42) ** 2 * (f > s) * .55 * ss(f * 5) * (1 - .5 * ss((f - .8) * 5)))[:, None]); return
    if a > LIFE: return
    n = int(R * 1.15); i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i + seed; v = np.stack([np.cos(th) * np.sin(ph), np.cos(ph), np.sin(th) * np.sin(ph)], 1) + r.normal(0, .045, (n, 3))      # evenly spread, a little hand-made
    ring = r.random(n) < .34; sp = np.where(ring, r.uniform(.50, .60, n), r.uniform(.93, 1.04, n)); life = LIFE * r.uniform(.74, 1., n); M = 64; j = np.linspace(0, 1, M)
    tl = .16 + .85 * ss(a / 1.2); s = np.clip(a - j * tl, 0, None)[None]; k = 2.2; d = 1 - np.exp(-k * s); fall = R * .115 * s ** 2 / (1 + .22 * s)
    px = cx + R * v[:, :1] * sp[:, None] * d; py = cy + R * v[:, 1:2] * sp[:, None] * d + fall
    u = a / life; br = (1 - ss((u - .30) / .70)) * (.84 + .16 * np.sin(a * r.uniform(2.5, 5, n) + r.uniform(0, 6.3, n))) * (.62 + .38 * (v[:, 2] * .5 + .5)) * ss(a / .10)
    hot = math.exp(-a * 3.6); mix = np.where(ring, .50, .06)[:, None]; head = (col * (1 - mix) + CREAM * mix) * (1 - hot) + CREAM * hot; w = (1 - j) ** 1.7 * (s[0] > 0)
    e = (head[:, None] * (1 - j[None, :, None]) + deep * j[None, :, None]) * (br[:, None] * w[None])[..., None] * 1.15; splat(b, px.ravel(), py.ravel(), e.reshape(-1, 3))
    splat(b, px[:, 0], py[:, 0], (head * .75 + CREAM * .25) * (br * 1.7)[:, None])
def draw(im, shells):
    H, W = im.shape[:2]
    for x, y, a, R, col, seed in shells:
        if not -RISE < a < LIFE: continue
        m = int(R * 2.4); x0, y0, x1, y1 = max(int(x) - m, 0), max(int(y) - m, 0), min(int(x) + m, W), min(int(y) + m, H)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        col = np.asarray(col, np.float32); b = np.zeros((y1 - y0, x1 - x0, 3), np.float32); shell(b, a, R, col, seed, x - x0, y - y0); b = cv2.GaussianBlur(b, (0, 0), .75) * 1.9
        q = cv2.resize(b, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); bl = cv2.GaussianBlur(q, (0, 0), 1.6) * .75 + cv2.GaussianBlur(q, (0, 0), 5) * .8 + cv2.GaussianBlur(q, (0, 0), 13) * .7
        if a >= 0: g = np.mgrid[0:q.shape[0], 0:q.shape[1]].astype(np.float32) * 4; rr = np.hypot(g[1] + x0 - x, g[0] + y0 - y); bl += (np.exp(-(rr / (R * .62)) ** 2) * .30 * math.exp(-a * 1.5) * ss(a / .12))[..., None] * (col * .7 + CREAM * .3)      # the sky lights up, softly
        e = b + cv2.resize(bl, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR); g = np.mgrid[y0:y1, x0:x1].astype(np.float32); edge = 1 - ss((np.maximum(np.abs(g[1] - x), np.abs(g[0] - y)) - m * .8) / (m * .2)); e *= edge[..., None]
        z = im[y0:y1, x0:x1]; rr = np.hypot(g[1] - x, g[0] - y); z *= (1 - .42 * ss(a / .5) * (1 - ss((a - 1.3) / 1.5)) * np.exp(-(rr / (R * 1.15)) ** 2) * edge)[..., None]; z[...] = 255 - (255 - z) * np.exp(-1.25 * e)
    return im
