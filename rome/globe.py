"""globe.py: the dusk globe from latitude-europe, with January sea warmth and sea ice (NOAA OISST). Indigo night, winter snow, city lights, and Europe as a glowing outline that slides west.
earth(t, cam, slide=, lift=, glow=, ghost=) -> float RGB HxWx3 (0..255). slide is in degrees and may run to -360."""
import math, os
from functools import lru_cache
import cv2, numba as nb, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; _b = np.load(os.path.join(HERE, 'data/ring.npz'))['box'].astype(float); X0, X1, Y0, Y1, Q = _b; FULL = X1 - X0 > 359; UX0, UY1, UQ = -25, 72, 64
A = lambda *v: np.array(v, f)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def sea_colour(c):
    """Sea temperature to colour: indigo, cornflower, rose, copper, gold."""
    x = [-2, 2, 5, 8, 10.5, 14, 18, 25]; p = [(15, 18, 44), (20, 29, 66), (33, 47, 94), (60, 66, 112), (96, 76, 108), (128, 88, 98), (150, 106, 94), (166, 132, 108)]; return np.stack([np.interp(c, x, [q[i] for q in p]) for i in range(3)], -1).astype(f)
@lru_cache(None)
def data():
    d = {}
    for n in ("ring", "uk", "world", "sea"):
        z = np.load(os.path.join(HERE, f"data/{n}.npz")); d.update({f"{n}_{k}": z[k] for k in z.files})
    u = cv2.resize(d["uk_uk"], None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA).astype(f) / 255; u = np.pad(u, 60); d["uk_s"], d["uk_g"] = cv2.GaussianBlur(u, (0, 0), 3), cv2.GaussianBlur(u, (0, 0), 10)
    e = d["uk_uk"].astype(f) / 255; d["uk_edge"] = np.clip((cv2.GaussianBlur(e, (0, 0), 2.4) - .5) * -4 + 1, 0, 1) * e
    d["sea_rgb"] = sea_colour(d["sea_sst"]); return d
@lru_cache(None)
def noises():
    r = np.random.default_rng(51)
    def n(s, lo=4.): q = r.standard_normal((1024, 1024)).astype(f); pad = lambda a, k: cv2.GaussianBlur(np.pad(a, 128, mode="wrap"), (0, 0), k)[128:-128, 128:-128]; a = pad(q, s) - .85 * pad(q, s * lo); return a / a.std()
    return n(9), n(3), n(1.1)
@lru_cache(None)
def stars():
    r = np.random.default_rng(3); v = r.normal(size=(4200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(4200) ** 5
def vec(la, lo, up=0.): a, b = math.radians(la), math.radians(lo); return np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]) * (1 + up)
class Cam:
    def __init__(s, lat, lon, dist, fov, cy, tilt=0.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); t = math.radians(tilt)
        s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy
    def project(s, la, lo, up=0.):
        p = vec(la, lo, up); q = p - s.c; z = q @ s.F; return W / 2 + s.f * (q @ s.R) / z, s.cy - s.f * (q @ s.U) / z, bool((s.c - p) @ p > .015)
def sphere(cam, X, Y, r):
    """Where each line of sight meets a ball of radius r."""
    X, Y = X.astype(f), Y.astype(f); d = np.stack([float(cam.F[i]) + X * float(cam.R[i]) + Y * float(cam.U[i]) for i in range(3)], -1); nr = cv2.sqrt(np.einsum('...i,...i', d, d)); d /= nr[..., None]; c_ = cam.c.astype(f); b = d @ c_; cc = float(cam.c @ cam.c); di = b * b - (cc - r * r); hit = (di > 0) & (b < 0)
    p = (c_ + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d) / r; return d, p, hit, b, cc, nr
def ll(p): return np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0]))
def ring(a, la, lo): return cv2.remap(a, ((lo - X0) % 360 * Q - .5).astype(f), ((Y1 - la) * Q - .5).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
def wrap(o): return (o + 184) % 360 - 184
def patch(a, la, lo, q=UQ, pad=0): return cv2.remap(a, ((wrap(lo) - UX0) * q - .5 + pad).astype(f), ((UY1 - la) * q - .5 + pad).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(f)
SUN = np.array([.30, .30, .90])
LIT = A(255, 196, 112)
# ---------- the slow part, one pixel at a time, compiled
@nb.njit(inline="always")
def _s(x, a, b): x = min(max((x - a) / (b - a), 0.), 1.); return x * x * (3 - 2 * x)
@nb.njit(inline="always")
def _b(a, x, y, wrapx):
    """Bilinear look-up in a 2-D array."""
    h, w = a.shape; x0 = math.floor(x); y0 = math.floor(y); fx = x - x0; fy = y - y0; x0 = int(x0); y0 = int(y0); x1 = x0 + 1; y1 = y0 + 1
    if wrapx: x0 %= w; x1 %= w
    else: x0 = min(max(x0, 0), w - 1); x1 = min(max(x1, 0), w - 1)
    y0 = min(max(y0, 0), h - 1); y1 = min(max(y1, 0), h - 1); return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy
@nb.njit(inline="always")
def _b3(a, x, y, c, wrapx):
    h, w = a.shape[0], a.shape[1]; x0 = math.floor(x); y0 = math.floor(y); fx = x - x0; fy = y - y0; x0 = int(x0); y0 = int(y0); x1 = x0 + 1; y1 = y0 + 1
    if wrapx: x0 %= w; x1 %= w
    else: x0 = min(max(x0, 0), w - 1); x1 = min(max(x1, 0), w - 1)
    y0 = min(max(y0, 0), h - 1); y1 = min(max(y1, 0), h - 1); return (a[y0, x0, c] * (1 - fx) + a[y0, x1, c] * fx) * (1 - fy) + (a[y1, x0, c] * (1 - fx) + a[y1, x1, c] * fx) * fy
@nb.njit(parallel=True, fastmath=True, cache=True)
def _ground(w, h, ss, cf, cy, F, R, U, C, t, slide, outline, fade, sun, box, left, top, rday, rland, rlit, rsh, rcoast, wday, wland, wlit, sst, sice, n1, n2, n3, uk, out, lit, per_, bm, vis_, u_, fd_):
    X0, X1, Y0, Y1, Q = box; cc = C[0] ** 2 + C[1] ** 2 + C[2] ** 2; D2 = 180 / math.pi
    for j in nb.prange(h):
        Y = (cy - (j + .5) / ss) / cf
        for i in range(w):
            X = (i + .5 - w / 2) / ss / cf; d0 = F[0] + X * R[0] + Y * U[0]; d1 = F[1] + X * R[1] + Y * U[1]; d2 = F[2] + X * R[2] + Y * U[2]; nr = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2); d0 /= nr; d1 /= nr; d2 /= nr; b = d0 * C[0] + d1 * C[1] + d2 * C[2]; per = math.sqrt(max(cc - b * b, 1e-9)); per_[j, i] = per; bm[j, i] = b < 0
            if b >= 0 or per > 1.004: lit[j, i] = 0; vis_[j, i] = 0; u_[j, i] = 0; fd_[j, i] = 1; out[j, i, 0] = out[j, i, 1] = out[j, i, 2] = 0; continue
            k = -b - math.sqrt(max(b * b - (cc - 1), 0.)); p0 = C[0] + k * d0; p1 = C[1] + k * d1; p2 = C[2] + k * d2; vis_[j, i] = min(max(-(d0 * p0 + d1 * p1 + d2 * p2), 0.), 1.); la = math.asin(min(max(p2, -1.), 1.)) * D2; lo = math.atan2(p1, p0) * D2
            ins = _s(la, Y0 + .3, Y0 + 3) * _s(-la, -Y1 + .2, -Y1 + 2) * _s(lo, X0 + .3, X0 + 3) * _s(-lo, -X1 + .3, -X1 + 3); rx = ((lo - X0) % 360) * Q - .5; ry = (Y1 - la) * Q - .5; wx = (lo + 180) / 360 * 4096 - .5; wy = (90 - la) / 180 * 2048 - .5; g0 = g1 = g2 = ld = lt = sh = cst = 0.
            if ins > 0: g0 = _b3(rday, rx, ry, 0, False) * ins; g1 = _b3(rday, rx, ry, 1, False) * ins; g2 = _b3(rday, rx, ry, 2, False) * ins; ld = _b(rland, rx, ry, False) * ins; lt = _b(rlit, rx, ry, False) * ins; sh = (_b(rsh, rx, ry, False) / 255 - .5) * ins; cst = _b(rcoast, rx, ry, False) / 255 * ins
            if ins < 1: q = 1 - ins; g0 += _b3(wday, wx, wy, 0, True) * q; g1 += _b3(wday, wx, wy, 1, True) * q; g2 += _b3(wday, wx, wy, 2, True) * q; ld += _b(wland, wx, wy, True) * q; lt += _b(wlit, wx, wy, True) * q
            ld /= 255; lt /= 255; lamb = min(max((p0 * sun[0] + p1 * sun[1] + p2 * sun[2]) * .35 + .74, .5), 1.08); s0 = s1 = s2 = 0.
            if ld < 1:
                sx = ((lo - left) % 360) / .5; sy = (top - la) / .5; r0 = 90 - la; gx = r0 * math.cos(lo / D2); gy = r0 * math.sin(lo / D2)
                rp = _b(n1, (gx * 26 + t * 5) % 1023, (gy * 26 + t * 2) % 1023, False) * .22 + _b(n2, (gx * 30 - t * 7) % 1023, (gy * 30 + t * 4) % 1023, False) * .30 * fade + _b(n3, (gx * 34 + t * 6) % 1023, (gy * 34 - t * 5) % 1023, False) * .10 * fade
                px = X * cf / 1080 * 2; py = (cy - Y * cf) / 1920; pa = math.exp(-(((px * .8 + .15) / .62) ** 2 + ((py - .60) / .30) ** 2)); m = (1 + rp * .085) * (1 + pa * .20); e = pa * min(max(rp * .5 - .12, 0.), 1.2) ** 2 * .42; s0 = _b3(sst, sx, sy, 0, True) * m + e * 200; s1 = _b3(sst, sx, sy, 1, True) * m + e * 190; s2 = _b3(sst, sx, sy, 2, True) * m + e * 220
                ice = min(max((_b(sice, sx, sy, True) - .22) / .5 + _b(n2, (gx * 13 + 40) % 1023, (gy * 13 + 9) % 1023, False) * .10, 0.), 1.) * (1 - ld)
                if ice > 0: z = _b(n1, (gx * 11 + 5) % 1023, (gy * 11 + 80) % 1023, False) * 3 + _b(n3, (gx * 40 + 5) % 1023, (gy * 40 + 80) % 1023, False) * 5; v = ice * .86; s0 = s0 * (1 - v) + (128 + z) * v; s1 = s1 * (1 - v) + (138 + z) * v; s2 = s2 * (1 - v) + (192 + z) * v
                v = cst * .34 * (1 - ice); s0 += 120 * v; s1 += 116 * v; s2 += 150 * v
            lum = (g0 + g1 + g2) / 765; v = (.60 + .12 * lum) * (1 + sh * (1.4 + .5 * lum)) * lamb * ld; m = lamb * (1 - ld); out[j, i, 0] = s0 * m + g0 * v; out[j, i, 1] = s1 * m + g1 * v; out[j, i, 2] = s2 * m + g2 * v; lit[j, i] = lt; u_[j, i] = 0; fd_[j, i] = 1
            if outline > .01:
                o = (lo - slide + 184) % 360 - 184; fd_[j, i] = 1 - _s(o, 27., 41.); ux = (o + 25) * 64 - .5; uy = (72 - la) * 64 - .5
                if per < 1 and 0 <= ux < uk.shape[1] - 1 and 0 <= uy < uk.shape[0] - 1: u_[j, i] = _b(uk, ux, uy, False) / 255
@nb.njit(parallel=True, fastmath=True, cache=True)
def _join(out, lit, bl, per, bm, vis, star, cc, k0, outline, dk, u, g, e):
    h, w = lit.shape
    for j in nb.prange(h):
        yy = j / (h - 1)
        for i in range(w):
            L = max(per[j, i] - 1, 0.) if bm[j, i] else .5; r1 = math.exp(-L / .011) * .95; r2 = math.exp(-L / .06) * .85; st = star[j, i]; k0_ = 17 * (1 - yy) + 30 * yy + st * .95 + r1 * 128 + r2 * 74; k1_ = 13 * (1 - yy) + 23 * yy + st * .92 + r1 * 146 + r2 * 62; k2_ = 32 * (1 - yy) + 50 * yy + st + r1 * 244 + r2 * 138
            aa = min(max((1 - per[j, i]) * k0 + .5, 0.), 1.) if bm[j, i] else 0.; o0, o1, o2 = out[j, i, 0], out[j, i, 1], out[j, i, 2]
            if aa > 0: lt = lit[j, i]; b = bl[j, i] * .9; am = (1 - math.exp(-.045 / max(vis[j, i], .04))) * .75; o0 = (o0 + lt * 293.25 + b * 190) * (1 - am) + 92 * am; o1 = (o1 + lt * 236.9 + b * 112) * (1 - am) + 98 * am; o2 = (o2 + lt * 147.2 + b * 52) * (1 - am) + 178 * am
            o0 = o0 * aa + k0_ * (1 - aa); o1 = o1 * aa + k1_ * (1 - aa); o2 = o2 * aa + k2_ * (1 - aa)
            if outline > .01: v = 1 - min(max(dk[j, i] * .75, 0.), .55) * outline; a = u[j, i] * .13 * outline; b = g[j, i] * 1.1 * outline; k = e[j, i] * outline; o0 = (o0 * v + a * 255 + b * 255) * (1 - k) + 318.75 * k; o1 = (o1 * v + a * 190 + b * 168) * (1 - k) + 290 * k; o2 = (o2 * v + a * 100 + b * 78) * (1 - k) + 222.5 * k
            out[j, i, 0] = o0; out[j, i, 1] = o1; out[j, i, 2] = o2
def earth(t, cam, slide=0., lift=0., glow=0., ss=None, ghost=0., outline=0.):
    ss = ss or float(os.environ.get("SS", 1.5)); D = data(); w, h = int(W * ss), int(H * ss); n1, n2, n3 = noises(); v_ = lambda a: tuple(float(x) for x in a); fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - .6), .35, 1)); e_ = lambda *s: np.empty(s, f); out, lit, per, vis, u, fd = e_(h, w, 3), e_(h, w), e_(h, w), e_(h, w), e_(h, w), e_(h, w); bm = np.empty((h, w), np.bool_)
    _ground(w, h, float(ss), float(cam.f), float(cam.cy), v_(cam.F), v_(cam.R), v_(cam.U), v_(cam.c), float(t), float(slide), float(outline), fade, v_(SUN / np.linalg.norm(SUN)), (float(X0), float(X1), float(Y0), float(Y1), float(Q)), float(D["sea_left"]), float(D["sea_top"]), *(D["ring_" + k] for k in ("day", "land", "lit", "sh", "coast")), *(D["world_" + k] for k in ("day", "land", "lit")), D["sea_rgb"], D["sea_ice"].astype(f), n1, n2, n3, D["uk_uk"], out, lit, per, bm, vis, u, fd)
    v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; st = cv2.GaussianBlur(st, (0, 0), .75 * ss)
    bl = cv2.GaussianBlur(lit, (0, 0), 3.2 * ss); e = g = dk = st
    if outline > .01: e = cv2.GaussianBlur(u, (0, 0), 1.7 * ss); e = np.clip(4 * e * (1 - e) * 1.25, 0, 1) ** 1.3 * fd; u *= fd; dk = cv2.GaussianBlur(e, (0, 0), 4 * ss); s = cv2.resize(e, (w // 3, h // 3), interpolation=cv2.INTER_AREA); g = cv2.resize(cv2.GaussianBlur(s, (0, 0), 3 * ss), (w, h), interpolation=cv2.INTER_LINEAR)
    cc = float(cam.c @ cam.c); _join(out, lit, bl, per, bm, vis, st, cc, float(cam.f * ss / math.sqrt(cc - 1)), float(outline), dk, u, g, e)
    im = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA); hi = cv2.resize(np.clip(out - 190, 0, None), (W // 2, H // 2), interpolation=cv2.INTER_AREA); im += cv2.resize(cv2.GaussianBlur(hi, (0, 0), 4), (W, H), interpolation=cv2.INTER_LINEAR) * .5
    return 255 * (1 - np.exp(-np.clip(im, 0, None) / 255 * 1.35)) / (1 - math.exp(-1.35)) * .98
