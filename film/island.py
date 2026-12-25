"""island.py: the UK as a solid block of real land floating over the globe. Stacked slices of the real heights, each put through the film's own camera, so it stays in true scale and perspective."""
from functools import lru_cache
import cv2, numpy as np
from globe import HERE, W, H, A, S, f, vec
R = 6371.
@lru_cache(None)
def uk():
    z = np.load(f"{HERE}/data/uk3d2.npz"); m = z["m"].astype(f) / 255; _, lb, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8)); ok = st[:, 4] > 90; ok[0] = 0; m = m * cv2.dilate(ok[lb].astype(np.uint8), np.ones((3, 3), np.uint8)); e = z["h"].astype(f); edge = m - cv2.erode(m, np.ones((5, 5), np.uint8))
    rgb = z["rgb"].astype(f); q = rgb.mean(-1, keepdims=True); rgb = np.clip(q + (rgb - q) * 1.12, 0, 255); return (rgb / 255) ** 1.2 * 228, m, cv2.GaussianBlur(e, (0, 0), 1.2) / 1200, z["box"].astype(float), edge
def draw(im, cam, la, lo, a, lift, spin=0., t=0.):
    """lift: km between the plateau and the underside"""
    if a <= .004: return
    rgb, m, e, (x0, x1, y0, y1, K), edge = uk(); hh, ww = m.shape; u = vec(la, lo); E = np.cross([0, 0, 1.], u); E /= np.linalg.norm(E); N = np.cross(u, E); c, s = np.cos(np.radians(spin)), np.sin(np.radians(spin)); E, N = E * c + N * s, N * c - E * s
    q = np.array([(x0, y1), (x1, y1), (x1, y0), (x0, y0)], float) - (0, 60); src = np.float32([(0, 0), (ww, 0), (ww, hh), (0, hh)]) - .5
    def corners(z): p = u[None] * (1 + z / R) + q[:, :1] / R * E + q[:, 1:] / R * N; d = p - cam.c; k = d @ cam.F; return np.float32(np.stack([W / 2 + cam.f * (d @ cam.R) / k, cam.cy - cam.f * (d @ cam.U) / k], 1))
    TH, RE = 30., 34.; top = corners(lift + TH + RE); bot = corners(0.); al = np.concatenate([top, bot]); X0, Y0 = np.maximum(np.floor(al.min(0)).astype(int) - 70, 0); X1, Y1 = np.minimum(np.ceil(al.max(0)).astype(int) + 70, (W, H)); w, h = X1 - X0, Y1 - Y0
    if w < 4 or h < 4: return
    SS = 2; sc = np.sqrt(abs(cv2.contourArea(top)) / (ww * hh)) * SS; pre = max(1., .55 / max(sc, 1e-3) * .9); g = lambda b: cv2.GaussianBlur(b, (0, 0), pre * .5) if pre > 1.05 else b
    def put(b, z, fl=cv2.INTER_LINEAR): M = cv2.getPerspectiveTransform(src, ((corners(z) - (X0, Y0)) * SS - .5).astype(f)); return cv2.warpPerspective(b, M, (w * SS, h * SS), flags=fl)
    mm = g(m); roi = im[Y0:Y1, X0:X1]
    sh = cv2.resize(put(mm, 0.), (w, h), interpolation=cv2.INTER_AREA); ll = min(lift, 520.); k = 3 + ll * .075; M = np.float32([[1, 0, ll * .075], [0, 1, ll * .10 + 3]]); sh = cv2.warpAffine(cv2.GaussianBlur(sh, (0, 0), k), M, (w, h)); roi *= 1 - (np.clip(sh * 1.15, 0, 1) * .74 * a)[..., None]                # its shadow on the plateau
    C = np.zeros((h * SS, w * SS, 3), f); Al = np.zeros((h * SS, w * SS), f); n = 22
    for i in range(n):                                                                       # the cut sides: dark rock below, warm light near the top
        v = i / (n - 1); b = put(mm, lift + TH * v); col = A(34, 26, 22) * (1 - v) ** 1.2 + A(126, 98, 72) * v ** 1.5 * (1 + .10 * (np.sin(v * 21) > .2)); C = C * (1 - b[..., None]) + col * b[..., None]; Al = np.maximum(Al, b)
    RG = g(rgb) + g(edge)[..., None] * A(40, 36, 26); L = 16
    for i in range(L):                                                                       # the land itself, slice by slice up its real heights
        v = i / (L - 1); b = mm * np.clip((e - v * .97) * 14 + 1, 0, 1) if i else mm; b = put(b, lift + TH + RE * v); T = put(RG, lift + TH + RE * v); C = C * (1 - b[..., None]) + T * b[..., None]; Al = np.maximum(Al, b)
    C = cv2.resize(C, (w, h), interpolation=cv2.INTER_AREA); Al = cv2.resize(Al, (w, h), interpolation=cv2.INTER_AREA)[..., None]; halo = cv2.GaussianBlur(Al, (0, 0), 16); halo = halo.reshape(h, w, 1) * (1 - Al); roi += halo * A(255, 226, 170) * .12 * a; roi *= 1 - Al * a; roi += C * a
