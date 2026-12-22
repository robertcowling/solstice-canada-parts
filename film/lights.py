"""lights.py: which flashes are lit in a frame, from the real list. real(h, ...) runs at true speed; lapse(...) squeezes the night."""
import numpy as np
from functools import lru_cache
import storm as S
BOXN = (6.5, 13.5, -76.5, -67.5)
@lru_cache(None)
def fl(): F = S.flashes(); k = (F[:, 1] > BOXN[0]) & (F[:, 1] < BOXN[1]) & (F[:, 2] > BOXN[2]) & (F[:, 2] < BOXN[3]); return F[k]
@lru_cache(None)
def lake():
    """Which flashes were over the lake's own water (the lake proper, south of the strait)."""
    F = fl(); (im, _), *_r = S.tex("mar")[0]; import cv2; m = (im[..., 3] > 110).astype(np.uint8); b = S.BOX["mar"]; q = im.shape[1] / (b[1] - b[0]); m[:int((b[3] - 10.72) * q)] = 0; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, l = cv2.connectedComponents(m); k = l == l[int((b[3] - 9.9) * q), int((-71.5 - b[0]) * q)]
    x, y = ((F[:, 2] - b[0]) * q).astype(int), ((b[3] - F[:, 1]) * q).astype(int); ok = (x >= 0) & (x < m.shape[1]) & (y >= 0) & (y < m.shape[0]); o = np.zeros(len(F), bool); o[ok] = k[y[ok], x[ok]]; return o, float(k.sum() / q / q * 111.2 ** 2 * np.cos(np.radians(9.8)))
def st(E): return np.clip((E / 1.6e-13) ** .42, .30, 1.9)
def size(A): return np.clip(np.sqrt(np.maximum(A, 1)) / 1000 * .75, 11, 30)
def env(d, dec=.16): return np.where(d < 0, 0, np.clip(d / .035, 0, 1) * (np.exp(-np.maximum(d, 0) / dec) + .55 * np.exp(-((d - .20) / .045) ** 2) + .3 * np.exp(-((d - .34) / .05) ** 2)))
def real(sec, h0, speed=1., dec=.16):
    """sec film seconds after h0 (GMT hours), the storm running at speed times life."""
    F = fl(); d = sec - (F[:, 0] - h0) * 3600 / speed; k = np.where((d > 0) & (d < 1.4))[0]; return [(F[i, 1], F[i, 2], float(env(d[i], dec) * st(F[i, 3])), float(size(F[i, 4])), int(i)) for i in k]
def heroes(t0, t1, hour, per=5.5, seed=1):
    """A few flashes a second to show whole; the rest keep the cloud glowing and leave their spark."""
    F = fl(); g = np.random.default_rng(seed); o = []; t = t0
    while t < t1:
        a, b = np.searchsorted(F[:, 0], [hour(t - .10), hour(t + .10)]); n = b - a; t_ = t; t += g.exponential(1 / per) * .6 + .4 / per
        if n < 2: continue
        w = F[a:b, 3] ** .5 * np.exp(-((F[a:b, 1] - 9.7) ** 2 + (F[a:b, 2] + 71.6) ** 2) / 1.6); w = w + 1e-12; o.append((t_, a + int(g.choice(n, p=w / w.sum()))))
    return o
def lapse(t, hour, H, glow=1.):
    F = fl(); o = [(F[i, 1], F[i, 2], float(env(t - a, .20) * st(F[i, 3]) * .85), float(size(F[i, 4])), int(i)) for a, i in H if 0 < t - a < 1.4]; h = hour(t); a, b = np.searchsorted(F[:, 0], [h - .16, h + .16]); k = np.exp(-((F[a:b, 0] - h) / .07) ** 2); return o + [(F[a + j, 1], F[a + j, 2], float(k[j] * .0135 * glow * st(F[a + j, 3])), 18., None) for j in range(b - a) if k[j] > .03]
@lru_cache(None)
def spread():
    """The satellite places a flash to within its 8 to 10 km pixel; scatter each one inside that, so the grid does not show."""
    return np.random.default_rng(8).normal(0, .042, (len(fl()), 2))
def marks(t, hour, h0=-9, a=1.):
    F = fl(); h = hour(t); i, j = np.searchsorted(F[:, 0], [h0, h]); rate = max((hour(t + .05) - hour(t - .05)) * 10, 1e-4); age = (h - F[i:j, 0]) / rate; J = spread(); return F[i:j, 1] + J[i:j, 0], F[i:j, 2] + J[i:j, 1], a * (.10 + .7 * np.exp(-age / .4))
def farlapse(h, w=.05, g=.10): F = S.flashes(); a, b = np.searchsorted(F[:, 0], [h - 2 * w, h + 2 * w]); k = np.exp(-((F[a:b, 0] - h) / w) ** 2); return np.stack([F[a:b, 1], F[a:b, 2], k * g * st(F[a:b, 3])], 1)
if __name__ == "__main__":
    o, km = lake(); F = fl(); print("lake area km2", round(km), "flashes over lake", o.sum(), "by hour", np.histogram(F[o, 0], np.arange(-2, 12))[0]); d = np.sort(F[o, 0]); print("first/last 0.5%", d[len(d) // 200], d[-len(d) // 200])
