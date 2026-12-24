"""sparks.py: one square kilometre, one year of lightning: 233 lights over the lake, 79 at the most struck place in the United States, one in the stormiest parts of England. Inside real cloud (GOES-19, 10 October 2026). frame(u, sc)"""
import math
from functools import lru_cache
import cv2, numpy as np
import real as R
f32 = np.float32; sm = R.sm; bl = R.bl; A = R.A; T1, T2, LEN = 3.05, 5.95, 9.05; X0, Y0, S = 100, 690, 880
@lru_cache(None)
def pts():
    """233 places, evenly loose; the 79 and the one are picked from them"""
    g = np.random.default_rng(21); p = [(.5, .5)]
    while len(p) < 233: c = g.uniform(.02, .98, (60, 2)); d = np.min(np.hypot(*(c[:, None] - np.array(p)[None]).transpose(2, 0, 1)), 1); p.append(tuple(c[np.argmax(np.minimum(d, .058) + g.uniform(0, .012, 60))]))
    p = np.array(p); k = [0]
    while len(k) < 79: d = np.min(np.hypot(*(p[:, None] - p[k][None]).transpose(2, 0, 1)), 1); d[k] = -1; k.append(int(np.argmax(np.minimum(d, .098) + g.uniform(0, .02, len(p)) * (d > 0))))
    r = np.full(233, 2); r[k] = 1; r[0] = 0; return p, r, g.uniform(0, 1, (233, 4))
@lru_cache(None)
def deck(): a = np.load(f"{R.C.D}/oct10/283_1100.npy")[700:1350, 330:760].astype(f32); a = cv2.GaussianBlur(a, (0, 0), 1.5); a = np.clip((a - np.percentile(a, 1)) / (np.percentile(a, 99.5) - np.percentile(a, 1)), 0, 1.1).astype(f32); return cv2.resize(a, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
def life(u, rank, g):
    """how bright each light is at u seconds"""
    on = g[:, 0] * .85 * (rank > 0); d = u - on; b = np.where(d < 0, 0, (1 + 2.2 * np.exp(-np.maximum(d, 0) / .13)) * (.80 + .20 * np.sin(u * (2.2 + 2 * g[:, 1]) + 6.28 * g[:, 2])))
    for r, t in ((2, T1), (1, T2)): e = u - t - g[:, 3] * .45; b = np.where((rank == r) & (e > 0), b * np.exp(-np.maximum(e, 0) / .10), b)
    return b
def frame(u, sc=1.):
    W, H = int(1080 * sc), int(1920 * sc); p, r, g = pts(); b = life(u, r, g); q = deck(); z = 1.0 + .035 * u / LEN; h, w = q.shape; k = max(W / w, H / h) * 1.04 * z; M = np.float32([[k, 0, W / 2 - k * w / 2], [0, k, H / 2 - k * h / 2]]); c = np.clip(cv2.warpAffine(q, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 1.2); c = np.clip(c + (c - bl(c, 22 * sc)) * 1.1, 0, 1.3)
    m = np.zeros((H, W), f32); x = (X0 + S * p[:, 0]) * sc; y = (Y0 + S * p[:, 1]) * sc; x = W / 2 + (x - W / 2) * z; y = (Y0 + S / 2) * sc + (y - (Y0 + S / 2) * sc) * z; xi, yi = x.astype(int), y.astype(int)
    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)): fx, fy = x - xi, y - yi; np.add.at(m, (yi + oy, xi + ox), (b * (fx if ox else 1 - fx) * (fy if oy else 1 - fy)).astype(f32))
    few = float(sm(np.float32(u), T2 + .2, T2 + .9)); G = lambda s: bl(m, s * sc) * (2 * math.pi * (s * sc) ** 2); core, halo, wide, sky = G(2.6 + 2.2 * few), G(9 + 5 * few), G(34 + 30 * few), G(120)
    im = (c ** 1.7)[..., None] * A(.030, .046, .072) + A(.002, .004, .009); im = im + (sky * .0052 * (1 + 5 * few))[..., None] * (c ** 1.4)[..., None] * A(.62, .40, .17) + (wide * (.060 + .10 * few))[..., None] * (.10 + c ** 1.3)[..., None] * A(1., .56, .20) + (halo * .34)[..., None] * A(1., .60, .24) + (core * 1.5)[..., None] * A(1.3, 1.1, .78)
    return R.G.finish(im.astype(f32), u, sc)
if __name__ == "__main__": cv2.imwrite("data/qs.jpg", np.hstack([frame(u, .4) for u in (.35, 1.8, 3.2, 4.8, 6.1, 8.)])[..., ::-1])
