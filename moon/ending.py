"""ending.py: the print ending for both supermoon films. frame(t, dur) -> 1080x1920 RGB: starts close on the Moon's path in the print, then one calm move out to the whole print on a light wall.
No words are drawn: y 230 to 470 is free wall for the title (dark ink reads there) once the move is over (about 65% through). Needs data/moon-print.png; py ending.py writes ending.jpg."""
import os, sys, math
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f32 = np.float32; PW = 716; PH = PW * 420 / 297; X0, Y0 = (W - PW) / 2, 560.0; BORDER = 15
MOON = (.1354, .2664)                                  # the Moon on the print, as fractions of its width and height
def ez(u): u = min(max(u, 0), 1); return u * u * u * (u * (6 * u - 15) + 10)
@lru_cache(None)
def art(): return cv2.cvtColor(cv2.imread(f"{HERE}/data/moon-print.png"), cv2.COLOR_BGR2RGB)
@lru_cache(None)
def small(): return cv2.resize(art(), (int(PW * 2), int(PH * 2)), interpolation=cv2.INTER_AREA)
@lru_cache(None)
def wall():
    """A plain warm-white wall in soft window light, with a narrow dark wood frame and its shadow, at twice size."""
    s = 2; h, w = H * s, W * s; Y, X = np.ogrid[0:h, 0:w]; Y, X = Y.astype(f32) / s, X.astype(f32) / s; g = np.random.default_rng(4); l = 1.0 - .10 * (X / W) - .07 * (Y / H) + .035 * np.exp(-((X - 200) / 420) ** 2 - ((Y - 420) / 620) ** 2); n = cv2.resize(cv2.GaussianBlur(g.normal(0, 1, (h // 2, w // 2)).astype(f32), (0, 0), 1.2), (w, h))
    im = np.array((242, 237, 231), f32) * (l + .010 * n)[..., None]; x0, y0, x1, y1 = [int(round(v * s)) for v in (X0 - BORDER, Y0 - BORDER, X0 + PW + BORDER, Y0 + PH + BORDER)]
    for dx, dy, b, a in ((26, 34, 34, .20), (9, 13, 11, .24), (2, 4, 3, .28)):
        m = np.zeros((h // 2, w // 2), f32); m[(y0 + dy * s) // 2:(y1 + dy * s) // 2, (x0 + dx * s) // 2:(x1 + dx * s) // 2] = 1; im *= 1 - a * cv2.resize(cv2.GaussianBlur(m, (0, 0), b * s / 2), (w, h))[..., None]
    yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(f32); e = np.minimum(np.minimum(xx, x1 - x0 - 1 - xx), np.minimum(yy, y1 - y0 - 1 - yy)) / s; top = (yy / s < BORDER) & (xx >= yy); im[y0:y1, x0:x1] = np.array((54, 45, 42), f32) * (1 + .20 * np.exp(-e / 1.6) + .10 * top - .35 * np.exp(-((e - BORDER) / 1.8) ** 2))[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
def frame(t, dur, move=None, push=.02):
    """move: seconds the pull-back takes (default 62% of dur). push: the slow drift in that runs to the end, so it never stands still."""
    u = ez((t - .5) / (move or max(dur * .62, .1))); z0 = 4.8; z = math.exp(math.log(z0) * (1 - u)) * (1 + push * min(max(t / dur, 0), 1)); mx, my = X0 + MOON[0] * PW, Y0 + MOON[1] * PH; k = min((z - 1) / (z0 - 1), 1)
    cx, cy = W / 2 + (mx - W / 2 + 14) * k, H / 2 + (my - H / 2 + 6 + 1.4 * min(t, 2)) * k; M = lambda s, ox, oy: np.float32([[z / s, 0, W / 2 - (cx - ox) * z], [0, z / s, H / 2 - (cy - oy) * z]])
    im = cv2.warpAffine(wall(), M(2, 0, 0), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32)
    A = art() if z > 1.9 else small(); s = A.shape[1] / PW; m = M(s, X0, Y0); q = 2 if z < 1.9 else 1; m = m * q; pr = cv2.warpAffine(A, m, (W * q, H * q), flags=cv2.INTER_LINEAR); al = cv2.warpAffine(np.full(A.shape[:2], 255, np.uint8), m, (W * q, H * q), flags=cv2.INTER_LINEAR)
    if q > 1: pr, al = (cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA) for a in (pr, al))
    al = al[..., None].astype(f32) / 255; return np.clip(im * (1 - al) + pr.astype(f32) * al + .5, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    for n, t in (("ending", 5.), ("data/ending_a", .2), ("data/ending_b", 2.)): cv2.imwrite(f"{HERE}/{n}.jpg", cv2.cvtColor(frame(t, 5.), cv2.COLOR_RGB2BGR), [1, 92])
