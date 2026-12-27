"""Fireworks as light: hundreds of sparks per shell with drag, gravity and curved trails, glitter, a flash that lights the ground, soft bloom."""
import math, numpy as np, cv2
from PIL import Image
W, H = 1080, 1920; C = lambda *v: np.array(v, np.float32) / 255
GOLD, AMBER, ROSE, CREAM, LILAC, CORAL, WHITE = C(255, 176, 48), C(255, 112, 24), C(255, 36, 116), C(255, 224, 170), C(170, 120, 255), C(255, 84, 60), C(255, 250, 236)
PAL = [(ROSE, GOLD), (GOLD, AMBER), (LILAC, CREAM), (CORAL, GOLD), (CREAM, ROSE), (ROSE, LILAC)]
KIND = ["peony", "chrys", "willow", "peony", "crackle", "ring", "chrys"]
def splat(b, x, y, c):
    h, w = b.shape[:2]; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
    for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        X, Y = x0 + dx, y0 + dy; m = (X >= 0) & (X < w) & (Y >= 0) & (Y < h); i = Y[m] * w + X[m]
        for q in range(3): b[..., q] += np.bincount(i, (c[..., q] * k)[m], w * h).reshape(h, w)
def shell(b, glow, x, y, a, seed, rad, kind):
    r = np.random.default_rng(seed); c1, c2 = PAL[seed % len(PAL)]
    if a < 0:                                                        # the climb: a comet with a dropping, swaying tail
        f = 1 + a / .7; s = np.linspace(0, .30, 46); g = np.clip(f - s, 0, 1); yy = y + rad * 1.9 * (1 - g) ** 1.8; xx = x + rad * .10 * np.sin(5 * g + seed) * (1 - g) + r.normal(0, 1, 46) * s * rad * .05
        splat(b, xx, yy, (CREAM * (1 - s / .30)[:, None] ** 1.5 + AMBER * .25 * (1 - s / .3)[:, None]) * (1.5 * min(1, f * 4)) * (f > s)[:, None]); return
    k, life, tl, gv = dict(peony=(3.2, 1.7, .22, .30), chrys=(2.8, 2.1, .50, .36), willow=(2.3, 3.0, .95, .62), crackle=(3.0, 2.1, .20, .30), ring=(3.0, 1.7, .26, .28))[kind]
    if a > life + .5: return
    n = int(np.clip(rad * 1.55, 80, 300)); v = r.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; sp = r.uniform(.90, 1.03, n); core = np.zeros(n, bool)
    if kind == "ring": t_ = r.uniform(0, 2 * math.pi, n); q = r.uniform(.3, .8); w_ = r.uniform(-.6, .6); v = np.stack([np.cos(t_) * math.cos(w_) - np.sin(t_) * q * math.sin(w_), np.cos(t_) * math.sin(w_) + np.sin(t_) * q * math.cos(w_), 0 * t_], 1); core = r.random(n) < .3; sp = np.where(core, r.uniform(.1, .42, n), sp)
    if kind in ("peony", "crackle"): core = r.random(n) < .3; sp = np.where(core, sp * .48, sp)
    if kind == "willow": v[:, 1] -= .25; sp *= r.uniform(.6, 1, n)
    lf = life * r.uniform(.72, 1.05, n); M = 44 if kind in ("willow", "chrys") else 24; j = np.linspace(0, 1, M); s = np.clip(a - j * tl, 0, None)[None] * np.ones((n, 1)); d = 1 - np.exp(-k * s); fall = gv * rad * (s - d / k) * 1.6
    px = x + rad * v[:, :1] * sp[:, None] * d; py = y + rad * v[:, 1:2] * sp[:, None] * d + fall; u = np.clip(a / lf, 0, 1); fr = np.random.default_rng(seed * 977 + int(a * 30))
    br = (1 - u) ** (.9 if kind != "willow" else .6) * np.where(a > .5 * life, fr.uniform(.35, 1.35, n), fr.uniform(.85, 1.1, n)); hot = .85 * math.exp(-a * 12); mix = np.clip((a - .35) / .8, 0, 1)
    col = (np.where(core[:, None], c2, c1) * (1 - mix * .6) + (c2 if kind != "willow" else AMBER) * mix * .6) if kind != "willow" else GOLD * (1 - mix * .5) + AMBER * mix * .5; col = np.broadcast_to(col, (n, 3)) * (1 - hot) + WHITE * hot
    wt = (1 - j) ** (1.5 if kind != "willow" else 1.1); wt = wt * (s[0] > 0) + 0; amp = {"willow": .62, "chrys": .8}.get(kind, 1.15) * min(1, 24 / M * 1.6)
    e = col[:, None] * (br[:, None] * wt[None] * amp)[..., None]; e = e * (1 - .45 * j[None, :, None]) + AMBER * (br[:, None] * wt[None])[..., None] * j[None, :, None] * .28; splat(b, px.ravel(), py.ravel(), e.reshape(-1, 3))
    head = np.repeat(np.arange(n), 5); jit = np.tile(np.array([[0, 0], [.8, 0], [-.8, 0], [0, .8], [0, -.8]]), (n, 1)); splat(b, px[head, 0] + jit[:, 0], py[head, 0] + jit[:, 1], (col * .8 + WHITE * .2)[head] * br[head, None] * 1.5)
    if kind == "crackle" and .75 < a < 2.2:                         # each star breaks into tiny white snaps
        m = int(n * 2.2 * math.sin(math.pi * (a - .75) / 1.45)); i = fr.integers(0, n, m); q = fr.normal(0, rad * .055, (m, 2)); 
        for o in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)): splat(b, px[i, 0] + q[:, 0] + o[0], py[i, 0] + q[:, 1] + o[1], np.broadcast_to(WHITE * (1.7 if o == (0, 0) else .7), (m, 3)))
    glow.append((x, y, rad, c1 * .6 + GOLD * .4, .7 * math.exp(-a * 14) + .30 * math.exp(-a * 2.1), rad * (.22 + .9 * min(1, a * 3))))
def fireworks(im, shells, disc=None):
    live = [q for q in shells if -.7 < q[2] < 3.5]
    if not live: return im
    b = np.zeros((H, W, 3), np.float32); G = []
    for x, y, a, seed, rad, kind in live: shell(b, G, x, y, a, seed, rad, kind)
    b = cv2.GaussianBlur(b, (0, 0), .8) * 1.9; sm = cv2.resize(b, (W // 4, H // 4), interpolation=cv2.INTER_AREA); bloom = cv2.GaussianBlur(sm, (0, 0), 1.4) * .9 + cv2.GaussianBlur(sm, (0, 0), 4.5) * 1.1 + cv2.GaussianBlur(sm, (0, 0), 13) * .9
    Y, X = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4; dim = np.zeros((H // 4, W // 4), np.float32)
    for x, y, rad, c, e, r_ in G: q = (X - x) ** 2 + (Y - y) ** 2; bloom += (np.exp(-q / (2 * (r_ * .8) ** 2)) * e * .55)[..., None] * c; dim += np.exp(-q / (2 * (rad * 1.05) ** 2)) * min(1, e * 1.6)
    e = b + cv2.resize(bloom, (W, H)); m = e.max(2, keepdims=True) + 1e-6; al = 1 - np.exp(-1.7 * m); hue = e / m; hue = hue + (1 - hue) * np.clip((m - 1.5) / 5, 0, .8); dim = np.clip(dim, 0, 1) * (np.clip((disc[2] - np.hypot(X - disc[0], Y - disc[1])) / 24, 0, 1) if disc else 1); dim = cv2.resize(1 - .38 * dim, (W, H))[..., None]; a = np.asarray(im.convert("RGB"), np.float32) * dim
    return Image.fromarray((a * (1 - al) + 255 * hue * al).clip(0, 255).astype(np.uint8)).convert("RGBA")
def show(x, y, t, t0, seed, rad, n=5, gap=.42, spread=1.):
    """A small display: one opener straight up, then the rest fanned out above it, each a different kind of shell."""
    r = np.random.default_rng(seed + 100); out = []
    for k in range(n):
        side = 0 if k == 0 else (1 if k % 2 else -1) * r.uniform(.45, 1.35) * spread; out.append((x + side * rad, y - rad * (1.05 if k == 0 else r.uniform(.5, 1.75)), t - t0 - k * gap * r.uniform(.8, 1.2), seed * 7 + k * 5 + k, rad * (1.12 if k == 0 else r.uniform(.62, 1.0)), KIND[(seed + k * 3) % 7] if k else ("chrys", "peony", "crackle")[seed % 3]))
    return out
