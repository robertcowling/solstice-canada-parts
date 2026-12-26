"""film2.py: the cinematic cut. Same voice, words, timings and NASA maps as film.py; new light, camera, living sea and real waves.
py film2.py --stills OUT.jpg t t .. | --full OUT_DIR t t .. | --part i n OUT.mp4 | --cover OUT.jpg
Measured: sea colour (NASA PACE; 1997-98 SeaWiFS), currents behind the threads and the height of the warm wave (NOAA). Ours: sunlight, its glitter, cloud (a NASA picture from another day), trade winds, rising water, and how high the wave stands."""
import datetime, json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numba as nb, numpy as np
import film as O
from film import M, CAP, END, N, m, meta, week, old, sea, rm, go, lub, seeds, X0, YT
from kit import *
SS = float(os.environ.get("SS", 1.5)); JADE = (140, 240, 190); nrm = lambda v: v / np.linalg.norm(v)
# one colour scale for every date: the poor water goes almost black so the living water glows
RAMP = np.array([(446, 1, 3, 20), (450, 2, 6, 33), (453.5, 3, 11, 52), (457, 4, 20, 74), (459.5, 5, 36, 92), (461.5, 7, 66, 104), (463.5, 14, 116, 116), (465.5, 34, 182, 140), (468, 88, 236, 160), (472, 150, 250, 172), (478, 140, 222, 136), (488, 158, 204, 112), (503, 186, 200, 120)], f)
LUT = np.stack([np.interp(np.arange(446, 503.01, .02), RAMP[:, 0], RAMP[:, j]) for j in (1, 2, 3)], -1).astype(f)
class View:
    """looks at a place from dist earth radii away, tilted from straight down, turned from north; sh moves the frame down"""
    def __init__(s, la, lo, dist, cy, tilt, turn, fov):
        u = vec(la, lo); e = nrm(np.cross([0, 0, 1.], u)); n = np.cross(u, e); q = math.radians(turn); n, e = n * math.cos(q) + e * math.sin(q), e * math.cos(q) - n * math.sin(q); t = math.radians(tilt); s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.cc = s.c @ s.c
    def project(s, p):
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); L = np.linalg.norm(q, axis=-1); b = np.einsum("...i,i", q, s.c) / L; di = b * b - (s.cc - 1); hit = np.where((di > 0) & (b < 0), -b - np.sqrt(np.maximum(di, 0)), 1e9); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, (z > .01) & (L < hit + .006)
    def at(s, la, lo, up=0.): x, y, v = s.project(vec(np.array([la]), np.array([lo]), up)); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def tex():
    r = lambda p, c=1: cv2.imread(f"{HERE}/data/{p}", c); d, n = r("day16.jpg")[..., ::-1], r("night16.jpg")[..., ::-1].astype(f); n = np.clip((n.max(-1) - 60) / 150, 0, 1) ** 1.3; g = np.random.default_rng(8); z = 0
    for s, a in ((1.1, .45), (2.4, .75), (5, 1.)): q = cv2.GaussianBlur(np.pad(g.normal(size=(1024, 1024)).astype(f), 32, 'wrap'), (0, 0), s)[32:-32, 32:-32]; z = z + q / q.std() * a
    gx, gy = z - np.roll(z, 1, 1), z - np.roll(z, 1, 0); return d.copy(), n + cv2.GaussianBlur(n, (0, 0), 3) * .8, r("cloud.jpg", 0), np.stack([gx / gx.std(), gy / gy.std()], -1).astype(f)
@lru_cache(None)
def paths(): z = np.load(f"{HERE}/data/paths.npz"); return {k: z[k] for k in "ab"}
@lru_cache(None)
def life(): r = np.random.default_rng(21); return r.random((60000, 3)).astype(f)
def threads(cam, which, t, speed, tail, ss, w, h, wide):
    """light carried by the measured currents: every thread is a real path, so the same t always gives the same picture"""
    P = paths()[which]; n, K = P.shape[:2]; R = life()[:n]; T = 11; age = (R[:, 0] * (K + 6) + t * speed * (.75 + .5 * R[:, 1])) % (K + 6); u = vec(P[:, 0, 0] / 400., P[:, 0, 1] / 200. + 180); x, y, v = cam.project(u); k = np.nonzero(v & (x > -160) & (x < W + 160) & (y > -160) & (y < H + 160))[0]; age = age[k]; br = (.25 + .75 * R[k, 2] ** 2) * np.clip(age / 6, 0, 1) * np.clip((K + 5 - age) / 10, 0, 1); a = np.clip(age[:, None] - tail * np.linspace(1, 0, T)[None], 0, K - 1.001); i = a.astype(int); q = (a - i)[..., None]; Q = P[k]; j = np.arange(len(k))[:, None]; Z = Q[j, i] * (1 - q) + Q[j, np.minimum(i + 1, K - 1)] * q; x, y, v = cam.project(vec(Z[..., 0] / 400., Z[..., 1] / 200. + 180, .0006)); ok = v.all(1); XY = np.stack([x, y], -1)[ok]; br = br[ok]; o = np.zeros((h, w), f); g = np.digitize(br, [.12, .3, .55])
    for b, lv in ((1, .30), (2, .55), (3, 1.)):
        for s0, s1, z in ((0, 4, .22), (4, 8, .55), (8, 11, 1.)):
            L = np.zeros((h, w), np.uint8); c = XY[g == b][:, s0:min(s1 + 1, 11)]
            if len(c): cv2.polylines(L, list((c * ss * 16).astype(np.int32)), False, 255, max(1, round(wide * ss)), cv2.LINE_AA, 4); o += L.astype(f) / 255 * lv * z
    return o
SX = lambda la, lo: ((lo - 120) * 2).astype(f); SY = lambda la: ((12 - la) * 2).astype(f)
@lru_cache(None)
def swell(): z = np.load(f"{HERE}/data/swell.npz")["s"]; la = np.arange(12, -12.01, -.5); return np.maximum(z, 0) * (1 - S(np.abs(la), 5, 11))[None, :, None]
@nb.njit(parallel=True, fastmath=True)
def march(d, b, c, cc, L, on, Hm, top):
    """follow each line of sight to the raised sea; changes L where it meets the wave first"""
    h, w = b.shape; got = np.zeros((h, w), np.float32); R = 180 / math.pi; nh, nw = Hm.shape
    def gap(s, x, y, z):
        px, py, pz = c[0] + s * x, c[1] + s * y, c[2] + s * z; r = math.sqrt(px * px + py * py + pz * pz); v = (12 - math.asin(pz / r) * R) * 2; u = ((math.atan2(py, px) * R) % 360 - 120) * 2
        if v < 0 or u < 0 or v >= nh - 1 or u >= nw - 1: return r - 1
        i, j = int(v), int(u); p, q = v - i, u - j; return r - 1 - ((Hm[i, j] * (1 - q) + Hm[i, j + 1] * q) * (1 - p) + (Hm[i + 1, j] * (1 - q) + Hm[i + 1, j + 1] * q) * p)
    for i in nb.prange(h):
        for j in range(w):
            D = b[i, j] ** 2 - (cc - top * top)
            if D <= 0 or b[i, j] >= 0: continue
            x, y, z = d[i, j, 0], d[i, j, 1], d[i, j, 2]; a0 = -b[i, j] - math.sqrt(D); a1 = L[i, j] if on[i, j] else -b[i, j] + math.sqrt(D); pv = a0
            for k in range(1, 49):
                s = a0 + (a1 - a0) * k / 48
                if gap(s, x, y, z) < 0:
                    for _ in range(12):
                        m_ = (pv + s) / 2
                        if gap(m_, x, y, z) < 0: s = m_
                        else: pv = m_
                    L[i, j] = s; got[i, j] = 1.; break
                pv = s
    return got
def height(day):
    k = min(max((day - 80) / 5, 0), 19.999); i = int(k); z = swell(); return (z[i] * (1 - k + i) + z[i + 1] * (k - i)).astype(f)
def earth(cam, st, t, sun, flow=("a", .8), cl=.75, wave=None, beat=0., own=.42, glint=1., wide=1.1, spd=5., tail=7., well=None, beat2=0.):
    """sun: direction. own: the sea's own light where the sun is off it. wave: (day, how high in earth radii a metre is drawn, strength)"""
    ss = SS; w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; di = b * b - (cam.cc - 1); L = -b - np.sqrt(np.maximum(di, 0)); hh = math.sqrt(cam.cc); per = np.sqrt(np.maximum(cam.cc - b * b, 1e-9)); up = np.arcsin(np.clip(b / hh, -1, 1)) + math.acos(min(1 / hh, 1)); on = (di > 0) & (b < 0); limb = np.where(b < 0, np.maximum(per - 1, 0), np.maximum(hh - 1, up * .3)).astype(f); aa = np.clip((1 - per) * cam.f * ss / math.sqrt(max(cam.cc - 1, .02)) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; hv = None
    if wave:
        Hm = height(wave[0]) * wave[1]; got = march(d, b, cam.c, cam.cc, L, on, Hm, 1 + float(Hm.max()) + 1e-4); aa = np.maximum(aa, got[..., None])
    p = cam.c + L[..., None] * d
    if wave: p /= np.sqrt((p * p).sum(-1))[..., None]
    u = p.astype(f); la, lo = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360; vis = np.clip(-(p * d).sum(-1), 0, 1).astype(f); mu = (p @ sun).astype(f); dd = d.astype(f); E_ = np.stack([-u[..., 1], u[..., 0], u[..., 0] * 0], -1); E_ /= np.maximum(np.sqrt((E_ ** 2).sum(-1)), 1e-3)[..., None]; N_ = np.cross(u, E_)
    # the sea: measured colour, lit
    V, a = sea(st); q = V.shape[1] / 270.; nm = rm(V, la, lo, q, i=cv2.INTER_CUBIC); ok = np.clip(rm(a, la, lo, a.shape[1] / 270.), 0, 1); c = LUT[np.clip((nm - 446) / .02, 0, len(LUT) - 1).astype(np.int32)]; sm = cv2.GaussianBlur(nm, (0, 0), ss * 1.4); fine = np.clip((nm - cv2.GaussianBlur(nm, (0, 0), ss * 11)) / 5, -1, 1); c = c * (1 + .24 * fine + .22 * np.tanh((cv2.Sobel(sm, cv2.CV_32F, 1, 0) + cv2.Sobel(sm, cv2.CV_32F, 0, 1)) / -6))[..., None]; c = c * ok[..., None] + A(5, 12, 34) * (1 - ok[..., None]); liv = S(nm, 460., 467.)
    if flow and flow[1] > .01: th = threads(cam, flow[0], t, spd, tail, ss, w, h, wide); gw = cv2.GaussianBlur(th, (0, 0), ss * 3.2); k = (np.minimum(th, 1.6) * .85 + gw * .7) * flow[1]; c = c * (1 + k * (.30 + .75 * liv))[..., None] + (k * (.08 + .34 * liv))[..., None] * A(84, 214, 140)
    if well is not None: k = cv2.remap(well, ((lo - 150) * 8).astype(f), ((6 - la) * 8).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]; c = c * (1 + .7 * k) + k * A(70, 205, 200) * .62
    c = c * (1 + .5 * beat * liv)[..., None]; rel = 0.
    if wave:
        gx, gy = cv2.Sobel(Hm, cv2.CV_32F, 1, 0) / 4 / math.radians(1), cv2.Sobel(Hm, cv2.CV_32F, 0, 1) / 4 / math.radians(1); mp = lambda q: cv2.remap(q, SX(la, lo), SY(la), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT); hv = mp(Hm); gx, gy = mp(gx) * 2, mp(gy) * 2; nn = u - E_ * gx[..., None] + N_ * gy[..., None]; nn /= np.sqrt((nn ** 2).sum(-1))[..., None]; rel = np.clip(((nn @ sun.astype(f)) - mu) * .8, -.26, .42); c = c * (1 - .50 * wave[2]); k = (S(hv / max(wave[1], 1e-6), .020, .150) * wave[2])[..., None]; hot = (A(206, 44, 50) * (1 - k) + A(255, 158, 72) * k) * (1.12 + .45 * beat2); c = c * (1 - .86 * k) + hot * .86 * k * (1 + .22 * fine[..., None])
    day = S(mu, -.09, .34); gold = np.exp(-((mu - .10) / .13) ** 2)[..., None]; lit = (own + (1.12 - own) * day)[..., None] * (1 + gold * A(.55, .10, -.28) * .8); c = c * lit * (1 + rel * 2.3)[..., None] if wave else c * lit
    # sun on the water: a soft path with a glitter that never repeats
    D_, NT, CL, WV = tex(); wv = lambda s, x, y: cv2.remap(WV, ((lo * s + x * t) % 1024).astype(f), ((la * s + y * t) % 1024).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); ppd = cam.f * ss / np.maximum(L, .05) * math.pi / 180; k1 = np.clip(ppd / 26, .12, 1).astype(f)[..., None]; g_ = wv(61, 11, 7) * k1 * .8 + wv(23, -9, 8) * k1 * .55; rough = .075; nw = u + (E_ * g_[..., :1] + N_ * g_[..., 1:]) * rough; nw /= np.sqrt((nw ** 2).sum(-1))[..., None]; hv2 = sun.astype(f) - dd; hv2 /= np.sqrt((hv2 ** 2).sum(-1))[..., None]; s1 = np.clip((nw * hv2).sum(-1), 0, 1); s0_ = np.clip((u * hv2).sum(-1), 0, 1); fr = .05 + .95 * (1 - vis) ** 4; sp = (s1 ** 300 * .9 + s0_ ** 38 * .13) * (.12 + 2.2 * fr) * S(mu, -.06, .10) * glint; low = np.exp(-np.maximum(mu, 0) / .30)[..., None]; sc = A(255, 244, 226) * (1 - low) + A(255, 176, 92) * low
    # land: real ground, real hills, real city lights
    l, sh = O.land(); lm = rm(l, la, lo, 12); k = S(lm, .34, .66)[..., None]; g = (rm(D_, la, lo, 16).astype(f) / 255) ** .85 * A(150, 150, 158) + A(10, 13, 22); g = g * (1 + 1.1 * rm(sh, la, lo, 12))[..., None] * (.10 + .95 * day)[..., None] * (1 + gold * A(.5, .08, -.25)); nt = rm(NT, la, lo, 16)[..., None] * (1 - S(mu, -.06, .16))[..., None]; g += nt * A(255, 186, 104) * 1.25; c = c * (1 - k) + g * k + np.clip(1 - np.abs(lm - .5) * 2.4, 0, 1)[..., None] * A(110, 150, 170) * (.10 + .28 * day)[..., None]; c += (sp * (1 - k[..., 0]))[..., None] * sc
    # cloud, floating just above, with its shadow; kept off the band
    if cl > .01:
        keep = (.30 + .70 * S(np.abs(la + 1), 7, 16)).astype(f); dr = t * .10; f1 = lambda x, y: np.clip((rm(CL, y, x + dr, 16, i=cv2.INTER_CUBIC).astype(f) - 62) / 193, 0, 1) ** 1.15; sl = sun - p * mu[..., None]; par = d + p * vis[..., None]; ca = np.maximum(vis, .12); pp = p - par / ca[..., None] * .0035; ps = p + sl / np.maximum(mu, .22)[..., None] * .0055; q = lambda p: (np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360, np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1)))); al = f1(*q(pp)) * keep * cl; c *= (1 - .55 * f1(*q(ps)) * keep * cl * day)[..., None]; cc_ = (A(236, 242, 250) * (.03 + 1.25 * day)[..., None] * (.62 + .5 * al[..., None])) * (1 + gold * A(.34, -.10, -.42)); al = np.clip(al * 1.25, 0, .93)[..., None]; c = c * (1 - al) + cc_ * al
    # air: blue by day, amber at the edge of night
    am = (1 - np.exp(-.055 / np.maximum(vis, .035)))[..., None]; dy = S(mu, -.16, .20)[..., None]; ed = np.exp(-((mu - .01) / .11) ** 2)[..., None]; air = A(64, 142, 232) * dy + A(255, 128, 58) * ed * .75 + A(8, 14, 38) * (1 - dy); c = c * (1 - am * .72) + air * am * .74
    # space
    tp = (cam.c + (-b)[..., None] * d); ms = ((tp @ sun) / np.maximum(per, 1e-6)).astype(f); ms = np.where(b < 0, ms, mu if False else ms); dy = S(ms, -.18, .22)[..., None]; ed = np.exp(-((ms + .01) / .13) ** 2)[..., None]; yy = np.linspace(0, 1, h, dtype=f)[:, None, None]; sky = np.zeros((h, w, 3), f) + A(2, 4, 13) * (1 - yy) + A(4, 8, 22) * yy; v, s = O.stars(); z = v @ cam.F; kk = z > .2; x, y = (W / 2 + cam.f * (v[kk] @ cam.R) / z[kk]) * ss, (cam.cy - cam.f * (v[kk] @ cam.U) / z[kk]) * ss; ins = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); g = np.zeros((h, w), f); g[y[ins].astype(int), x[ins].astype(int)] = s[kk][ins] * 900 + 26; sky += cv2.GaussianBlur(g, (0, 0), .75 * ss)[..., None] * A(.92, .97, 1); e1, e2 = np.exp(-limb / .007)[..., None], np.exp(-limb / .030)[..., None]; sky += e1 * (A(120, 196, 255) * dy * 1.05 + A(255, 150, 70) * ed * 1.1 + A(8, 16, 44)) + e2 * (A(30, 88, 186) * dy * .62 + A(200, 70, 34) * ed * .55)
    c = c * aa + sky * (1 - aa)
    # the sun itself, with its light spilling over the rim
    sb = cam.c @ sun; sl_ = math.sqrt(max(cam.cc - sb * sb, 1e-9)); seen = 1. if sb > 0 else float(S(sl_ - 1, -.012, .030)); z = sun @ cam.F
    if seen > .01 and z > .15:
        sx, sy = (W / 2 + cam.f * (sun @ cam.R) / z) * ss, (cam.cy - cam.f * (sun @ cam.U) / z) * ss; Yy, Xx = np.ogrid[:h, :w]; r = np.hypot(Xx - sx, Yy - sy) / ss; fl = lambda s: np.exp(-(r / s) ** 1.25)[..., None].astype(f); streak = (np.exp(-np.abs(Yy - sy) / ss / 3.) * np.exp(-np.abs(Xx - sx) / ss / 260.))[..., None].astype(f); c += seen * (fl(15) * A(255, 246, 226) * 5 * (1 - aa * .8) + fl(62) * A(255, 196, 122) * .95 + fl(230) * A(255, 138, 70) * .26 + streak * A(255, 206, 150) * .5)
    return cv2.resize(c.astype(f), (W, H), interpolation=cv2.INTER_AREA)
# ---------------------------------------------------------------- shots: time, latitude, longitude, distance, height on screen, tilt, turn (90 = facing east), lens | sun latitude, longitude
CUT = [0., m("orbit") - .12, m("band") - .42, m("life") - .30, m("year") - .32, m("why") - .36, m("heart") - .38, m("land") - .42, m("back") - .45, 99]
K_ = lambda *k: list(k)
SHOTS = [
    K_((-.1, 0, 214, .92, 1010, 66, 90, 50, -4, 311.5), (3.4, 0, 223, .84, 1010, 67, 90, 50, -4, 311)),
    K_((3., 3, 214, 1.90, 960, 0, 0, 40, -14, 286), (7.4, 2, 209, 1.66, 960, 0, 0, 40, -14, 268)),
    K_((7., 2, 214, 1.74, 960, 0, 0, 40, -18, 312), (10.4, 2, 208, 1.50, 960, 0, 0, 40, -14, 246)),
    K_((10., 0, 238, .40, 900, 60, -90, 50, 4, 137), (14.4, 0, 221, .48, 890, 59, -90, 50, 4, 117), (17.6, 0, 214, 1.16, 900, 48, -90, 50, 4, 88)),
    K_((17.2, 1, 214, 1.50, 950, 6, 0, 40, -16, 214), (23.5, 1, 219, 1.28, 950, 9, 0, 40, -12, 206), (27.8, 1, 223, 1.18, 950, 11, 0, 40, -8, 286)),
    K_((27.4, 0, 234, .58, 940, 62, -90, 50, 4, 136), (37.2, 0, 224, .52, 920, 62, -90, 50, 3, 118.5)),
    K_((36.8, 0, 202, .84, 900, 43, 16, 46, 16, 262), (48.6, 0, 238, .74, 900, 45, -8, 46, 16, 292)),
    K_((48., -6, 268, .86, 960, 28, 28, 44, 10, 200), (55.9, -7, 277, .66, 960, 34, 22, 44, 8, 190)),
    K_((55.6, 0, 214, 1.10, 1040, 60, 90, 48, -3, 308), (61., 0, 214, 1.34, 1000, 42, 54, 44, -6, 292), (64.2, 1, 214, 1.58, 960, 4, 4, 40, -14, 240), (67.4, 1, 212, 1.72, 960, 0, 0, 40, -14, 230)),
]
def key(K, t):
    T = np.array([k[0] for k in K]); V = np.array([[*k[1:3], math.log(k[3]), *k[4:]] for k in K], float); t = min(max(t, T[0]), T[-1]); d = np.diff(V, axis=0) / np.diff(T)[:, None]; g = np.zeros_like(V); g[0], g[-1] = d[0], d[-1]
    for n in range(1, len(T) - 1): a, b = d[n - 1], d[n]; g[n] = np.where(a * b > 0, 2 * a * b / np.where(a + b == 0, 1, a + b), 0)
    n = min(int(np.searchsorted(T, t, "right")) - 1, len(T) - 2); s = T[n + 1] - T[n]; u = (t - T[n]) / s; return V[n] * (1 + 2 * u) * (1 - u) ** 2 + V[n + 1] * u * u * (3 - 2 * u) + g[n] * s * u * (1 - u) ** 2 - g[n + 1] * s * u * u * (1 - u)
def shot(t): i = next(i for i in range(len(SHOTS)) if t < CUT[i + 1]); v = key(SHOTS[i], t); return i, View(v[0], v[1], math.exp(v[2]), *v[3:7]), vec(v[7], v[8])
FEB, APR = 8., 24.; _ = 0
def heart(t): x = min(max((t - m("heart") + .3) / (m("heart_end") + .6 - m("heart")), 0), 1); return 87 + 63 * x
def state(t, i):
    if i == 0: return go(t, .25, 5.9, 0, N), 0., 0.
    if i == 1: return go(t, .25, 5.9, 0, N), 0., 0.
    if i in (2, 3): return 0., 0., 0.
    if i == 4: return go(t, m("year") + .9, m("gone") + 1.5, 0, N), 0., 0.
    if i == 5: return go(t, m("why") + 1.6, m("why_end") + .2, FEB, N - 4), 0., 0.
    if i == 6: return heart(t) / 7, 0., 0.
    if i == 7: return float(N), 0., 0.
    return float(N), ez(t, m("back") + 1.4, m("after") + .7), ez(t, m("green") - 1.5, m("green") + .9)
def label(t, i):
    k, o, e = state(t, i)
    if o > .5: return "August 1998" if e > .55 else "December 1997"
    return (meta()[1][0] + datetime.timedelta(days=round(7 * k))).strftime("%B %Y")
def lines(im, cam, P, col, core, a, wide=2.4, glow=7.):
    if a <= .01 or not P: return
    q = 2; L = np.zeros((H * q, W * q), np.uint8)
    for la, lo, up, br in P:
        x, y, v = cam.project(vec(la, lo, up)); 
        for j in range(len(x) - 1):
            if v[j] and v[j + 1] and br[j + 1] > .02 and max(abs(x[j]), abs(y[j]), abs(x[j + 1]), abs(y[j + 1])) < 5000: cv2.line(L, (int(x[j] * q * 16), int(y[j] * q * 16)), (int(x[j + 1] * q * 16), int(y[j + 1] * q * 16)), int(min(br[j + 1], 1) * 255), max(1, int(round(wide * q / 2))), cv2.LINE_AA, 4)
    l = cv2.resize(L, (W, H), interpolation=cv2.INTER_AREA).astype(f) / 255; g = cv2.GaussianBlur(l, (0, 0), glow); im += (l[..., None] * A(*core) * .9 + g[..., None] * A(*col) * 1.0) * a
def welling(t, t0, t1):
    """cold, rich water coming up along the equator: soft blooms that open and fade, fewer and weaker as the winds fail (drawn)"""
    k = 1 - .97 * ez(t, t0 + 2., t1 - .6); o = np.zeros((96, 1000), f); R = O.seeds()
    for i in range(180):
        a, b, c, d = R[i % 90]; b = b + i // 90 * .5; u = (t * (.26 + .10 * c) + b) % 1; cyc = int(t * (.26 + .10 * c) + b)
        if d > k: continue
        x, y = 40 + ((i * 137.508 + cyc * 61.8) % 115) * 8, 48 + (a - .5) * 30; s_ = 2 + 8 * u ** .7; Y, X = np.ogrid[:96, :1000]; x0, x1 = int(max(x - 70, 0)), int(min(x + 70, 1000)); q = np.hypot((X[:, x0:x1] - x) / 1.25, Y - y); o[:, x0:x1] += np.exp(-(q / s_) ** 2) * .62 * math.sin(math.pi * u) ** 1.4 * min(1, (k - d) * 8)
    return np.minimum(o, 1.6) * (.35 + .65 * k)
def grade(im, t):
    y, x = np.mgrid[:H, :W].astype(f); vg = 1 - .30 * np.clip(np.hypot((x - W / 2) / 900, (y - H / 2) / 1240) - .35, 0, 1) ** 1.3; im = im * vg[..., None]; g = cv2.resize(np.clip(im - 165, 0, 900), (W // 4, H // 4), interpolation=cv2.INTER_AREA); bl = cv2.GaussianBlur(g, (0, 0), 4) * .30 + cv2.GaussianBlur(g, (0, 0), 18) * .22 + cv2.GaussianBlur(g, (0, 0), 60) * .14; im = im + cv2.resize(bl, (W, H), interpolation=cv2.INTER_CUBIC); cv = lambda x: 255 * (1 - np.exp(-np.maximum(x, 0) / 255 * 1.5)) ** 1.10; mx = np.maximum(im.max(-1, keepdims=True), 1e-3); im = cv(mx) / mx * im * .62 + cv(im) * .38; im = im * 1.04; return np.clip(im, 0, 255)
def frame(t, words=True):
    i, cam, sun = shot(t); bt = sum(lub(t, m("beat") - .1 + j * .95) for j in range(2)); st = state(t, i); kw = {}
    if i in (0, 1): kw = dict(flow=("a" if st[0] < N / 2 else "b", .55 * abs(math.cos(math.pi * min(max((st[0] / N - .35) / .3, 0), 1)))), own=.72 if i == 0 else .42)
    elif i == 2: kw = dict(flow=("a", .6), own=.05 + .37 * ez(t, m("band") - .2, m("band") + 1.5))
    elif i == 3: kw = dict(flow=("a", 1.), wide=1.4, spd=6., tail=9., cl=.6, own=.66, glint=.8)
    elif i == 4: q = st[0] / N; kw = dict(flow=("a" if q < .5 else "b", .6 * abs(math.cos(math.pi * min(max((q - .35) / .3, 0), 1)))), own=.42)
    elif i == 5: kw = dict(flow=("a", .35), wide=1.2, own=.60 - .26 * ez(t, m("food"), m("why_end")), cl=.45, glint=.8, well=welling(t, m("why") + .3, m("why_end")))
    elif i == 6: kw = dict(flow=("a", .35), wave=(heart(t), .42 * ez(t, m("heart") - .4, m("heart") + 1.), 1.), own=.62, cl=.35, glint=.4, beat2=sum(math.exp(-((t - m('hb') - x) / .16) ** 2) * y for x, y in ((0, 1.), (.32, .6), (1.05, .9), (1.37, .5))))
    elif i == 7: kw = dict(flow=("b", .5), own=.40, cl=.8, glint=.7)
    else: kw = dict(flow=None, own=.34 + .30 * ez(t, m("green") - 1, m("green") + 1), cl=.55, glint=1.)
    im = earth(cam, st, t, sun, beat=bt, **kw)
    if i == 3:
        a = win(t, m("third") - .1, CUT[4] + .4, .25, .3); u = ez(t, m("third") - .1, m("third") + 1.6)
    if i == 5:
        a = win(t, m("why") + .3, m("heart"), .6, .5); lines(im, cam, O.trades(t, m("why") + .5, m("why_end")), (150, 200, 240), (236, 246, 255), a * .6, 1.8, 7.)
    im = grade(im, t) * (1 - ez(t, END + .1, END + .72))
    k = min(1, *(abs(t - c) / .16 for c in CUT[1:9])); im *= .25 + .75 * k                                  # a breath of dark on each cut
    y = np.arange(H, dtype=f)[:, None, None]; im *= 1 - .50 * np.clip((520 - y) / 330, 0, 1) ** 1.2 - .42 * np.clip((y - 1420) / 420, 0, 1)
    if i == 3: text(im, (540, 1386), "12,000 km", 104, PAPER, ez(t, m("third") + .1, m("third") + .6) * (1 - ez(t, CUT[4] - .3, CUT[4])), face="Gloock-Regular")
    if i == 7:
        a = win(t, m("land") + .6, m("back") - .4, .5, .4); fl = ez(t, m("floods") + .3, m("floods") + .9)
        for la, lo, s, k, z in ((-.6, -90.6, "Galápagos", a, 38), (-1.4, -78.4, "Ecuador", a * fl, 50), (-9.6, -75.4, "Peru", a * fl, 58)): x, y_, v = cam.at(la, lo); text(im, (x, y_ - (44 if z == 38 else 0)), s, z, PAPER, k * v, face="Gloock-Regular")
    im += np.random.default_rng(int(t * 1000)).normal(0, 1.5, (H, W, 1)).astype(f)
    if not words: return np.clip(im, 0, 255).astype(np.uint8)
    text(im, (540, 214), "warmsector.com", 28, STONE, .9); a = 1 - ez(t, m("band") - .75, m("band") - .42); text(im, (540, 326), "The Pacific Ocean", 104, a=a, face="Gloock-Regular"); text(im, (540, 444), "has *changed colour*", 104, a=a, face="Gloock-Regular"); text(im, (540, 1570), label(t, i), 72, a=a, face="Gloock-Regular"); text(im, (540, 312), label(t, i), 68, a=ez(t, m("band") - .3, m("band") + .1) * (1 - ez(t, END - .2, END + .3)), face="Gloock-Regular")
    s = {5: "winds and rising water, drawn", 6: "sea level, NOAA satellites, height exaggerated", 8: "chlorophyll, NASA SeaWiFS" if t > m("after") + .3 else ""}.get(i, "NASA PACE satellite, colours enhanced"); s = "NASA PACE colour, NOAA currents" if i == 3 else s; e = CUT[i + 1]; text(im, (540, 370), s, 28, STONE, win(t, max(CUT[i], m("band") - .2) + .2, min(e, END + .3) - .05, .4, .3) if i != 8 or t < m("after") + .3 else win(t, m("after") + .3, END + .3, .4, .3))
    text(im, (540, 1470), "Josh Willis, NASA Jet Propulsion Laboratory", 28, STONE, win(t, m("nasa") + .3, m("heart_end") + .4))
    for p, q, s in CAP:
        if p - .05 <= t < q: text(im, (540, 1566), s, 50, a=ez(t, p - .05, p + .10))
    return np.clip(im, 0, 255).astype(np.uint8)
def cover():
    im = frame(0., False).astype(f); text(im, (540, 366), "The Pacific Ocean", 106, face="Gloock-Regular"); text(im, (540, 486), "has *changed colour*", 106, face="Gloock-Regular"); return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = sys.argv; cv2.setNumThreads(int(os.environ.get("CVT", 6)))
    if a[1] == "--cover": cv2.imwrite(a[2], cover()[..., ::-1], [1, 95])
    elif a[1] == "--stills": n = 5; o = [cv2.resize(frame(float(t)), (432, 768), interpolation=cv2.INTER_AREA) for t in a[3:]]; o += [o[0] * 0] * (-len(o) % n); cv2.imwrite(a[2], np.vstack([np.hstack(o[i:i + n]) for i in range(0, len(o), n)])[..., ::-1], [1, 90])
    elif a[1] == "--full": [cv2.imwrite(f"{a[2]}/{float(t):05.1f}.jpg", frame(float(t))[..., ::-1], [1, 93]) for t in a[3:]]
    elif a[1] == "--part":
        import imageio_ffmpeg
        i, n = int(a[2]), int(a[3]); T = round((END + .75) * FPS); r = range(T * i // n, T * (i + 1) // n); p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", a[4]], stdin=subprocess.PIPE)
        for k in r: p.stdin.write(frame(k / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0
