"""globe.py: the Earth with its sea surface stretched up and down by the real geoid (EGM2008), ray by ray. Land rides on it. A flat cut can slice the near side away to show what lies below (drawn).
earth(cam, X=) -> RGB HxWx3 (0..255), distance along each ray. X is how many times the bumps are stretched: 0 is the true shape as the eye would see it."""
import math, os
from functools import lru_cache
import cv2, numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; A = lambda *v: np.array(v, f); SS = float(os.environ.get("SS", 1.5)); RE = 6371000.; HOLE = (4.67, 78.75)
if os.environ.get("NT"): nb.set_num_threads(int(os.environ["NT"]))
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + np.asarray(up))[..., None]
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees, looking towards bearing head, the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., head=0., fov=36.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); b = math.radians(head); fw = n * math.cos(b) + e * math.sin(b); t = math.radians(tilt); s.F = -u * math.cos(t) + fw * math.sin(t); s.R = np.cross(fw, u); s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist
    def project(s, p): q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, np.sqrt((q * q).sum(-1)), ((s.c - p) * p).sum(-1) > .01
    def at(s, la, lo, up=0.): x, y, d, v = s.project(vec(la, lo, up)[None]); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def data():
    z = np.load(f"{HERE}/data/tex.npz"); g = np.load(f"{HERE}/data/geoid.npz")["n"].astype(f); m = 111195 / 12; la = 90 - (np.arange(2160) + .5) / 12; b = cv2.GaussianBlur(np.hstack([g[:, -40:], g, g[:, :40]]), (0, 0), 4)[:, 40:-40]
    return dict(n=g, c=z["c"], l=z["l"], s=z["s"], gx=(np.gradient(b, axis=1) / (m * np.maximum(np.cos(np.radians(la)), .1))[:, None]).astype(f), gy=(-np.gradient(b, axis=0) / m).astype(f))
def geoid(la, lo): g = data()["n"]; la, lo = np.broadcast_arrays(np.atleast_1d(np.asarray(la, f)), np.atleast_1d(np.asarray(lo, f))); return cv2.remap(g, ((lo.reshape(-1, 1) + 180) % 360 * 12 - .5).astype(f), ((90 - la.reshape(-1, 1)) * 12 - .5).astype(f), 1, borderMode=cv2.BORDER_REPLICATE).reshape(la.shape)
def up(la, lo, X, m=0.): return (geoid(la, lo) + m) * X / RE
J = dict(fastmath=True, inline="always")
@nb.njit(**J)
def bil(a, x, y):
    h, w = a.shape; y = min(max(y, 0.), h - 1.001); i = math.floor(x); j = int(y); u = x - i; v = y - j; i = int(i) % w; k = (i + 1) % w
    return (a[j, i] * (1 - u) + a[j, k] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, k] * u) * v
@nb.njit(**J)
def bil3(a, x, y, c):
    h, w = a.shape[:2]; y = min(max(y, 0.), h - 1.001); i = math.floor(x); j = int(y); u = x - i; v = y - j; i = int(i) % w; k = (i + 1) % w
    return (a[j, i, c] * (1 - u) + a[j, k, c] * u) * (1 - v) + (a[j + 1, i, c] * (1 - u) + a[j + 1, k, c] * u) * v
@nb.njit(**J)
def ss(x, a, b): x = min(max((x - a) / (b - a), 0.), 1.); return x * x * (3 - 2 * x)
@nb.njit(**J)
def n2(N, x, y):
    i = math.floor(x); j = math.floor(y); u = x - i; v = y - j; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); i = int(i) & 255; j = int(j) & 255; i1 = (i + 1) & 255; j1 = (j + 1) & 255
    return (N[j, i] * (1 - u) + N[j, i1] * u) * (1 - v) + (N[j1, i] * (1 - u) + N[j1, i1] * u) * v
@nb.njit(**J)
def fb(N, x, y): return .5 * n2(N, x, y) + .27 * n2(N, x * 2.03 + 7, y * 2.03 + 3) + .15 * n2(N, x * 4.1 + 1, y * 4.1 + 9) + .08 * n2(N, x * 8.3 + 5, y * 8.3)
@nb.njit(**J)
def mix3(p, q, k): return p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k, p[2] + (q[2] - p[2]) * k
@nb.njit(**J)
def sea(n):
    """colour of the sea by its height: near-black violet deep in the dip, cobalt, plum, then copper rose where it is piled up"""
    K = (-106., -88., -62., -34., -5., 28., 58., 86.); C = ((30., 16., 92.), (44., 34., 168.), (38., 74., 206.), (36., 62., 146.), (44., 40., 98.), (104., 52., 96.), (190., 92., 92.), (246., 166., 116.)); q = C[0]
    if n >= K[7]: return C[7]
    for i in range(7):
        if n >= K[i]: q = mix3(C[i], C[i + 1], min(max((n - K[i]) / (K[i + 1] - K[i]), 0.), 1.))
    return q
@nb.njit(fastmath=True, cache=True)
def row(j, out, dep, cov, w, sc, fl, cy, C, F, R, U, N, tc, tl, ts, gx, gy, X, off, pn, pe, pu, tm, rings, rim, tint, Z, slab, plume, warmth, px, bed, flow, fa):
    E = X / 6371000.; top = 92 * E + 1e-3; rad = 57.29577951308232; cc = C[0] ** 2 + C[1] ** 2 + C[2] ** 2
    for i in range(w):
        x_ = ((i + .5) / sc - 540.) / fl; y_ = (cy - (j + .5) / sc) / fl; dx = F[0] + x_ * R[0] + y_ * U[0]; dy = F[1] + x_ * R[1] + y_ * U[1]; dz = F[2] + x_ * R[2] + y_ * U[2]; n = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= n; dy *= n; dz *= n
        b = dx * C[0] + dy * C[1] + dz * C[2]; di = b * b - (cc - (1 + top) ** 2)
        if di <= 0 or b > 0: continue
        t = max(-b - math.sqrt(di), 0.); tend = -b + math.sqrt(di); hit = 0; la = lo = g = 0.; x = y = z = 0.; r = 1.
        if off < 1.2:                                                # the near side is gone: start at the cut
            dn = dx * pn[0] + dy * pn[1] + dz * pn[2]; s0 = C[0] * pn[0] + C[1] * pn[1] + C[2] * pn[2] - off
            if s0 > 0:
                if dn >= -1e-9: continue
                tc_ = -s0 / dn
                if tc_ > tend: continue
                if tc_ > t:
                    t = tc_; x = C[0] + t * dx; y = C[1] + t * dy; z = C[2] + t * dz; r = math.sqrt(x * x + y * y + z * z); la = math.asin(min(max(z / r, -1.), 1.)) * rad; lo = math.atan2(y, x) * rad; g = bil(N, (lo + 180) * 12 - .5, (90 - la) * 12 - .5)
                    if r < 1 + g * E: hit = 2
        if hit == 0:
            tp = t
            for k in range(260):
                x = C[0] + t * dx; y = C[1] + t * dy; z = C[2] + t * dz; r = math.sqrt(x * x + y * y + z * z); la = math.asin(z / r) * rad; lo = math.atan2(y, x) * rad; g = bil(N, (lo + 180) * 12 - .5, (90 - la) * 12 - .5); gap = r - 1 - g * E
                if gap <= 0:
                    a_, b_ = tp, t
                    for q in range(12):
                        m = .5 * (a_ + b_); x = C[0] + m * dx; y = C[1] + m * dy; z = C[2] + m * dz; r = math.sqrt(x * x + y * y + z * z); la = math.asin(z / r) * rad; lo = math.atan2(y, x) * rad; g = bil(N, (lo + 180) * 12 - .5, (90 - la) * 12 - .5)
                        if r - 1 - g * E <= 0: b_ = m
                        else: a_ = m
                    t = b_; hit = 1; break
                tp = t; t += min(max(gap * .55, px * t * .7), .03)
                if t > tend: break
        if hit == 0: continue
        dep[j, i] = t; cov[j, i] = 1.; ux = x / r; uy = y / r; uz = z / r
        if hit == 1:
            tx = (lo + 180) * 24 - .5; ty = (90 - la) * 24 - .5; L = bil(tl, tx, ty) / 255; cs = bil(ts, tx, ty) / 255; sx = bil(gx, (lo + 180) * 12 - .5, (90 - la) * 12 - .5); sy = bil(gy, (lo + 180) * 12 - .5, (90 - la) * 12 - .5)
            ch = math.sqrt(max(ux * ux + uy * uy, 1e-9)); ex, ey = -uy / ch, ux / ch; nx_, ny_, nz_ = -uz * ux / ch, -uz * uy / ch, ch                               # east, north
            Nx = ux - X * (sx * ex + sy * nx_); Ny = uy - X * (sx * ey + sy * ny_); Nz = uz - X * sy * nz_; m = 1 / math.sqrt(Nx * Nx + Ny * Ny + Nz * Nz); Nx *= m; Ny *= m; Nz *= m
            lx = -.62 * ex + .34 * nx_ + .71 * ux; ly = -.62 * ey + .34 * ny_ + .71 * uy; lz = .34 * nz_ + .71 * uz; df = max(Nx * lx + Ny * ly + Nz * lz, 0.) / .71; vis = max(-(dx * Nx + dy * Ny + dz * Nz), .03); v0 = max(-(dx * ux + dy * uy + dz * uz), .03)
            s = sea(g * tint - 40. * (1 - tint)); w1 = n2(Z, lo * 9 + tm * .5, la * 9 - tm * .2) + n2(Z, lo * 21 - tm * .6, la * 21 + tm * .3) - 1.
            hx, hy, hz = lx - dx, ly - dy, lz - dz; hn = 1 / math.sqrt(hx * hx + hy * hy + hz * hz); sp = max((Nx * hx + Ny * hy + Nz * hz) * hn, 0.); gl = sp ** 20 * .17 + sp ** 110 * .20 * (1 + .5 * w1)
            li = (.34 + .72 * df * df) * (1 - .42 * ss(-g, 62., 106.) * min(X / 6000., 1.)); q0 = s[0] * li + 120 * gl; q1 = s[1] * li + 128 * gl; q2 = s[2] * li + 190 * gl; q0 *= 1 + .05 * w1; q1 *= 1 + .05 * w1; q2 *= 1 + .05 * w1
            if rings > .001:                                         # a line every five metres, a brighter one every twenty five, and light sliding down them
                sl = math.sqrt(sx * sx + sy * sy); mpp = max(sl * px * t * 6371000. / max(v0, .16), 1e-5); a5 = abs((g / 5. + .5) - math.floor(g / 5. + .5) - .5) * 5.; a25 = abs((g / 25. + .5) - math.floor(g / 25. + .5) - .5) * 25.; fd = ss(mpp, 2.2, .7)
                c5 = math.exp(-(a5 / mpp / 1.05) ** 2) * fd; c25 = math.exp(-(a25 / mpp / 1.7) ** 2); gw = math.exp(-(a5 / mpp / 5.) ** 2) * .16 * fd; ph = (g / 32. + tm * .21) % 1.; pu_ = ph ** 5 * ss(-g, 18., 60.); wt = (.24 + 1.0 * pu_) * (1 - .72 * L); e = (c5 * .75 + c25 * .55 + gw) * wt * rings
                cd = ss(g, 5., 45.); q0 += e * (128 + 127 * cd); q1 += e * (176 - 4 * cd); q2 += e * (255 - 105 * cd)
                if rim > .001: rr = abs(g + 90.); bx = ss(la, -34., -24.) * ss(-la, -30., -24.) * ss(lo, 48., 56.) * ss(-lo, -110., -102.); e = (math.exp(-(rr / mpp / 2.4) ** 2) * 1.3 + math.exp(-(rr / mpp / 13.) ** 2) * .5) * rim * bx; q0 += 255 * e; q1 += 208 * e; q2 += 140 * e
            ll = .42 + .72 * df; q0 = q0 * (1 - L) + bil3(tc, tx, ty, 0) * ll * L; q1 = q1 * (1 - L) + bil3(tc, tx, ty, 1) * ll * L; q2 = q2 * (1 - L) + bil3(tc, tx, ty, 2) * ll * L; q0 += 150 * cs; q1 += 150 * cs; q2 += 196 * cs
            am = (1 - math.exp(-.052 / v0)) * .82; q0 = q0 * (1 - am) + 84 * am; q1 = q1 * (1 - am) + 80 * am; q2 = q2 * (1 - am) + 186 * am
        else:                                                        # the cut face: e across (east), v up towards the hole, both in earth radii
            e = x * pe[0] + y * pe[1] + z * pe[2]; v = x * pu[0] + y * pu[1] + z * pu[2]; dkm = (1 + g * E - r) * 6371.; R0 = r - g * E * ss(r, .55, 1.); an = math.atan2(e, v)
            if bed < .999: dkm = (bed - r) * 6371.; R0 = r if r < .5465 else .5465 + (r - .5465) * .4535 / (bed - .5465)
            if bed < .999 and r > bed:                               # the sea itself, cut through: deeper is darker, and streaks run off to where the pull is stronger
                dw = 1 + g * E - r; k = math.exp(-dw / .055); q0 = 14 + 34 * k; q1 = 40 + 104 * k; q2 = 118 + 118 * k; w_ = fb(Z, an * 16 + tm * .06, r * 60) - .5; q0 += 16 * w_; q1 += 34 * w_; q2 += 40 * w_
                y_ = (r - g * E * .5) * 210 + (9. if an > 0 else 0.); st = .6 * n2(Z, abs(an) * 11 - flow * 2.2, y_) + .4 * n2(Z, abs(an) * 19 - flow * 3.8 + 50., y_ * 1.7); st = ss(st, .56, .95) * fa * .42 * ss(abs(an), .0, .08); q0 += 120 * st; q1 += 175 * st; q2 += 150 * st
                k = math.exp(-((r - bed) / .004) ** 2); q0 += 90 * k; q1 += 70 * k; q2 += 60 * k
            elif R0 < .5465:                                           # the core
                k = ss(R0, .10, .5465); q0 = 236 - 40 * k; q1 = 118 - 34 * k; q2 = 66 - 2 * k; k2 = .80 + .24 * fb(Z, x * 9 + e * 7 + tm * .05, v * 12 - tm * .06); q0 *= k2; q1 *= k2; q2 *= k2
            else:
                u = (R0 - .5465) / .4535; nn = fb(Z, an * 11 + 40, R0 * 26 + 3) - .5; q0 = 116 - 46 * u + 46 * nn; q1 = 40 - 6 * u + 20 * nn; q2 = 74 + 18 * u + 26 * nn; bd = math.exp(-((R0 - .896) / .004) ** 2) * .16; q0 += 120 * bd; q1 += 90 * bd; q2 += 130 * bd
                wb = (fb(Z, e * 9 + 9, v * 9 - tm * .10) - .5)
                # hot rock: a broad pile on the core under Africa, and plumes lifting off its edge to spread below the dip
                pile = math.exp(-((an + .62) / .40) ** 2) * .30; h0 = ss(.5465 + pile * (1 + .7 * wb) - R0, -.030, .045) * (.55 + .45 * plume)
                H_ = h0
                for a0, a1, wd, dl in ((-.30, -.055, .030, .0), (-.17, .035, .024, .22)):
                    pr = min(max((plume - dl) / (1 - dl), 0.), 1.); u1 = min(max((R0 - .56) / .375, 0.), 1.); ac = a0 + (a1 - a0) * u1 ** 1.25 + .035 * math.sin(R0 * 26 + a0 * 40 - tm * .8) * (1 - u1); hw = wd * (1 + .5 * wb * 2) * (1 + .7 * ss(.70 - R0, 0., .14)); tipr = .56 + .385 * pr
                    H_ = max(H_, math.exp(-((an - ac) * R0 / hw) ** 2) * ss(tipr - R0, -.02, .03) * (pr > 0)); H_ = max(H_, math.exp(-(((an - ac) * R0) / (.03 + .20 * ss(pr, .75, 1.) + .035 * pr)) ** 2 - ((R0 - (tipr - .022)) / (.030 - .006 * ss(pr, .75, 1.))) ** 2) * ss(pr, .02, .2))
                H_ = min(H_ * (1 + .55 * wb), 1.); q0 += (255 - q0) * H_; hg = .55 * H_ * H_ + .75 * (wb + .2); q1 += (84 + 128 * hg - q1) * H_; q2 += (62 + 44 * hg - q2) * H_
                # the old sea floor: a cold sheet that sank and came to rest on the core
                if slab > .001:
                    s1 = 0.
                    for k in range(90):
                        w_ = k / 89.
                        if w_ > slab: break
                        k1 = ss(w_, .46, .80); aa = .345 - .16 * w_ + .030 * math.sin(w_ * 9) * (1 - k1) - .30 * max(w_ - .60, 0.) ** 1.25 * 1.9; rr = .968 - .398 * (1 - (1 - min(w_ / .74, 1.)) ** 1.45)
                        dd = ((an - aa) * R0) ** 2 + (R0 - rr) ** 2; s1 = max(s1, math.exp(-dd / (.0155 * (1 + .5 * wb)) ** 2))
                    q0 += (74 - q0) * s1; q1 += (166 - q1) * s1; q2 += (255 - q2) * s1
                k = math.exp(-(dkm / 60.) ** 2); q0 += (236 - q0) * k; q1 += (206 - q1) * k; q2 += (220 - q2) * k; k = ss(230. - dkm, 0., 60.) * .35 * (1 - H_); q0 += (52 - q0) * k; q1 += (36 - q1) * k; q2 += (84 - q2) * k
        out[j, i, 0] = q0; out[j, i, 1] = q1; out[j, i, 2] = q2
@nb.njit(parallel=True, fastmath=True, cache=True)
def march(w, h, sc, fl, cy, C, F, R, U, N, tc, tl, ts, gx, gy, X, off, pn, pe, pu, tm, rings, rim, tint, Z, slab, plume, warmth, px, bed, flow, fa):
    out = np.zeros((h, w, 3), np.float32); dep = np.full((h, w), 99., np.float32); cov = np.zeros((h, w), np.float32)
    for j in nb.prange(h): row(j, out, dep, cov, w, sc, fl, cy, C, F, R, U, N, tc, tl, ts, gx, gy, X, off, pn, pe, pu, tm, rings, rim, tint, Z, slab, plume, warmth, px, bed, flow, fa)
    return out, dep, cov
@lru_cache(None)
def noise(): r = np.random.default_rng(8).random((256, 256)).astype(f); p = cv2.GaussianBlur(np.tile(r, (3, 3)), (0, 0), .6)[256:512, 256:512]; return (np.argsort(np.argsort(p.ravel())) / p.size).reshape(p.shape).astype(f)
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(5200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(5200) ** 5
def sky(cam, sc, cov, halo=1.):
    w, h = int(W * sc), int(H * sc); X, Y = np.meshgrid(((np.arange(w) + .5) / sc - 540) / cam.f, (cam.cy - (np.arange(h) + .5) / sc) / cam.f); lim = cv2.distanceTransform((cov < .5).astype(np.uint8), cv2.DIST_L2, 5).astype(f) / sc / cam.f * (cam.dist + .35); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    s = np.ones((h, w, 3), f) * (A(12, 9, 27) * (1 - yy) + A(19, 15, 38) * yy); v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * sc, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * sc; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 760 + 40; s += cv2.GaussianBlur(st, (0, 0), .75 * sc)[..., None] * A(1, .94, 1)
    return (s + (np.exp(-lim / .010)[..., None] * A(138, 124, 246) * .8 + np.exp(-lim / .06)[..., None] * A(62, 46, 130) * .9) * halo).astype(f)
PU = vec(*HOLE); PE = np.cross([0, 0, 1.], PU); PE /= np.linalg.norm(PE); PS = -np.cross(PU, PE)          # the cut runs east to west through the bottom of the dip; south is taken away
def earth(cam, X=10000., off=9., tm=0., rings=1., rim=0., tint=1., slab=0., plume=0., dim=1., bed=1., flow=0., fa=0.):
    D = data(); sc = SS; w, h = int(W * sc), int(H * sc); o, dep, cov = march(w, h, sc, cam.f, float(cam.cy), cam.c, cam.F, cam.R, cam.U, D["n"], D["c"], D["l"], D["s"], D["gx"], D["gy"], float(X), float(off), PS, PE, PU, float(tm), float(rings), float(rim), float(tint), noise(), float(slab), float(plume), 1., 1 / (cam.f * sc), float(bed), float(flow), float(fa))
    m = cov[..., None]; o = o * dim + sky(cam, sc, cov, 1. if off > 1.2 else .6) * (1 - m); return cv2.resize(o, (W, H), interpolation=cv2.INTER_AREA), cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
if __name__ == "__main__":
    import sys, time; O = []
    for a, k in (((1, 80, 1.35, 1080, 50, 0), {}), ((3, 79, .75, 1200, 64, 0), dict(rim=1.)), ((0, 112, 1.7, 1050, 40, 10), {}), ((4.67, 78.75, 1.15, 760, 82, 0), dict(off=0., slab=1., plume=1.)), ((3, 79, 1.35, 1080, 42, 0), dict(X=0., tint=0., rings=.0))):
        t = time.time(); im, _ = earth(Cam(*a), tm=2., **k); print(round(time.time() - t, 1)); O.append(cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (432, 768), interpolation=3))
    cv2.imwrite(HERE + "/work/g.jpg", np.hstack(O)[..., ::-1])
