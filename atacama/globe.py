"""globe.py: the real relief of South America raised off a dusk globe, ray by ray, with a real day of cloud lying on it and a slice that can open the ground.
earth(cam, ex=, cloud=, cut=, drop=) -> float RGB HxWx3 (0..255), depth HxW (earth radii from the camera; big where there is sky)"""
import math, os
from functools import lru_cache
import cv2, numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32; A = lambda *v: np.array(v, f); SS = float(os.environ.get("SS", 1.5)); RE = 6371000.
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + np.asarray(up))[..., None]
class Cam:
    """Looks at a place from dist earth radii away, tipped back by tilt degrees (0 is straight down), looking towards bearing head, with the place at height cy on screen."""
    def __init__(s, lat, lon, dist, cy, tilt=0., head=0., fov=38.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); b = math.radians(head); fw = n * math.cos(b) + e * math.sin(b); t = math.radians(tilt); s.F = -u * math.cos(t) + fw * math.sin(t); s.R = np.cross(fw, u); s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy; s.dist = dist; s.ppd = s.f / dist * math.pi / 180
    def project(s, p):
        """points (n,3) -> x, y, depth along the ray, facing the camera"""
        q = p - s.c; z = q @ s.F; zz = np.maximum(z, 1e-4); return W / 2 + s.f * (q @ s.R) / zz, s.cy - s.f * (q @ s.U) / zz, np.sqrt((q * q).sum(-1)), ((s.c - p) * p).sum(-1) > .01
    def at(s, la, lo, up=0.): x, y, d, v = s.project(vec(la, lo, up)[None]); return float(x[0]), float(y[0]), bool(v[0])
@lru_cache(None)
def data():
    d = {}
    for n in ("real", "realc"): z = np.load(f"{HERE}/data/{n}.npz"); d.update({k: (z[k].astype(f) if z[k].dtype in (np.int16, np.float16) else z[k]) for k in z.files})
    d['hfb'] = cv2.resize(d['hb'][22 * 40:48 * 40, 18 * 40:44 * 40], None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR); d['hfb'][d['hf'] <= 0] = 0; return d
def relief(h, b, r): return np.where(h > 0, np.maximum(b + np.where(h > b, (h - b) * f(r), (h - b) * f(r * .55)), 3.), h).astype(f)           # the range, with its peaks stretched only r as much
BOX = (-100., 14., 40.); CB = (-98., 4., 22.)          # west, north, pixels a degree: ground, cloud
@nb.njit(fastmath=True, inline="always")
def bil(a, x, y):
    h, w = a.shape; x = min(max(x, 0.), w - 1.001); y = min(max(y, 0.), h - 1.001); i = int(x); j = int(y); u = x - i; v = y - j
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v
@nb.njit(fastmath=True, inline="always")
def bil3(a, x, y, k):
    h, w = a.shape[:2]; x = min(max(x, 0.), w - 1.001); y = min(max(y, 0.), h - 1.001); i = int(x); j = int(y); u = x - i; v = y - j
    return (a[j, i, k] * (1 - u) + a[j, i + 1, k] * u) * (1 - v) + (a[j + 1, i, k] * (1 - u) + a[j + 1, i + 1, k] * u) * v
@nb.njit(fastmath=True, inline="always")
def ss(x, a, b): x = min(max((x - a) / (b - a), 0.), 1.); return x * x * (3 - 2 * x)
@nb.njit(fastmath=True, inline="always")
def inbox(la, lo): return ss(lo, -99.8, -96) * ss(-lo, 34.2, 38) * ss(la, -57.8, -54) * ss(-la, -13.8, -10)
@nb.njit(fastmath=True, inline="always")
def infine(la, lo): return ss(lo, -81.9, -80.5) * ss(-lo, 56.1, 57.5) * ss(la, -33.9, -32.5) * ss(-la, 8.1, 9.5)
@nb.njit(fastmath=True, inline="always")
def ground(la, lo, h, hw, hf, lod):
    k = inbox(la, lo); g = 0.; q = infine(la, lo) * lod
    if q < 1:
        if k > 0: g = k * bil(h, (lo + 100) * 40 - .5, (14 - la) * 40 - .5)
        if k < 1: g += (1 - k) * bil(hw, (lo + 180) * 10 - .5, (90 - la) * 10 - .5)
    if q > 0: g = g * (1 - q) + q * bil(hf, (lo + 82) * 160 - .5, (-8 - la) * 160 - .5)
    return g
@nb.njit(fastmath=True, inline="always")
def shadow(la, lo, al, E, h, hw, hf, lod, sun, w):
    """how much low sun reaches this spot past the ranges in its way"""
    rad = 57.29577951308232; cl = max(math.cos(la / rad), .2); hz = math.sqrt(sun[0] ** 2 + sun[1] ** 2); te = sun[2] / hz; dx = sun[0] / hz * rad / cl; dy = sun[1] / hz * rad; s = .0007; k = 1.
    for i in range(30):
        z = al + s * te + s * s * .5
        if z > 6600 * E: break
        k = min(k, .5 + (z - max(ground(la + dy * s, lo + dx * s, h, hw, hf, lod), 0.) * E) / (s * w))
        if k <= 0: return 0.
        s *= 1.19
    return k * k * (3 - 2 * k)
@nb.njit(fastmath=True, inline="always")
def n3(N, x, y, z):
    i = math.floor(x); j = math.floor(y); k = math.floor(z); u = x - i; v = y - j; w = z - k; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w); i = int(i) & 63; j = int(j) & 63; k = int(k) & 63; i1 = (i + 1) & 63; j1 = (j + 1) & 63; k1 = (k + 1) & 63
    a = (N[k, j, i] * (1 - u) + N[k, j, i1] * u) * (1 - v) + (N[k, j1, i] * (1 - u) + N[k, j1, i1] * u) * v; b = (N[k1, j, i] * (1 - u) + N[k1, j, i1] * u) * (1 - v) + (N[k1, j1, i] * (1 - u) + N[k1, j1, i1] * u) * v; return a * (1 - w) + b * w
@nb.njit(fastmath=True, inline="always")
def fbm(N, x, y, z): return .50 * n3(N, x, y, z) + .26 * n3(N, x * 2.03 + 7, y * 2.03 + 3, z * 2.03) + .15 * n3(N, x * 4.1 + 1, y * 4.1 + 9, z * 4.1) + .09 * n3(N, x * 8.3, y * 8.3 + 5, z * 8.3)
@nb.njit(fastmath=True)
def dens(N, la, lo, m, wet, low, tm, cut):
    """how thick the drawn cloud is at height m: rain cloud banked on the far side of the wall, flat cloud trapped over the sea"""
    o = 0.; e = lo + 67.3
    if wet > .001 and e > 0 and m > 2300:
        big = n3(N, lo * .55 + 31, la * .55 + 3, 2.5 + tm * .05); top = 5000 + 2300 * math.exp(-e / 5.) * (.35 + big) + 1500 * big; base = 4300 - 1500 * ss(e, .5, 5.)
        if m < top + 900 and m > base - 500:
            s = fbm(N, lo * 1.55 - tm * .10, la * 1.55, m / 1050 - tm * .06); p = ss(m, base - 350, base + 350) * (1 - ss(m, top - 1900, top + 700)); o = min(max((s - .74 + .46 * p - 1.0 * (1 - ss(e, 0., 2.8))) * 5.5, 0.), 1.) * wet * (1 - ss(la, cut + 2, cut + 9)) * ss(p, 0., .12)
    if low > .001 and lo < -70.2 and m < 1500 and m > 330:
        s = fbm(N, lo * 2.1 + tm * .13, la * 2.1, m / 520.); top = 1010 + 260 * (n3(N, lo * 1.3 + tm * .06, la * 1.3, 9.5) - .5); p = ss(m, 420, 640) * (1 - ss(m, top - 170, top + 200)); o += min(max((s - .72 + .50 * p) * 5., 0.), 1.) * ss(-lo, 70.25, 71.) * low * (1 - ss(la, cut + 8, cut + 13)) * ss(p, 0., .12)
    return o
@nb.njit(fastmath=True, cache=True)
def row(j, out, dep, cov, w, hh, sc, fl, cy, C, F, R, U, h, hw, col, colw, hf, cf, gx, gy, ca, cb, ct, ex, cex, cut, drop, sun, cloud, dim, warm, cold, px, N3, wet, low, tm, near, haze):
    E = ex / 6371000.; CE = cex / 6371000.; top = max((10900. if wet > .001 else 6900.) * E, 13500. * CE * (1. if cloud > .01 else 0.)) + 1e-4; rad = 57.29577951308232; cc = C[0] ** 2 + C[1] ** 2 + C[2] ** 2; deep = -7600. * E * .55
    if True:
        for i in range(w):
            X = ((i + .5) / sc - 540.) / fl; Y = (cy - (j + .5) / sc) / fl; dx = F[0] + X * R[0] + Y * U[0]; dy = F[1] + X * R[1] + Y * U[1]; dz = F[2] + X * R[2] + Y * U[2]; n = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= n; dy *= n; dz *= n
            b = dx * C[0] + dy * C[1] + dz * C[2]; r2 = (1 + top) ** 2; di = b * b - (cc - r2)
            if di <= 0 or (b > 0 and cc > r2): continue
            lod = 1 - ss(max(math.sqrt(cc) - 1, .02) * px * rad, .010, .024); t = max(-b - math.sqrt(di), 0.); tend = -b + math.sqrt(di); hit = 0; tau = 1.; cr = 0.; cg = 0.; cbl = 0.; tp = t; la = 0.; lo = 0.; al = 0.; first = True
            for k in range(900):
                x = C[0] + t * dx; y = C[1] + t * dy; z = C[2] + t * dz; r = math.sqrt(x * x + y * y + z * z); al = r - 1; la = math.asin(z / r) * rad; lo = math.atan2(y, x) * rad; g = ground(la, lo, h, hw, hf, lod); south = la < cut; gs = max(g, 0.) * E
                if south: gs -= drop
                gap = al - gs
                if gap <= 0:
                    a_, b_ = tp, t                                    # close in on the surface
                    for q in range(9):
                        m = .5 * (a_ + b_); x = C[0] + m * dx; y = C[1] + m * dy; z = C[2] + m * dz; r = math.sqrt(x * x + y * y + z * z); la = math.asin(z / r) * rad; lo = math.atan2(y, x) * rad; g = ground(la, lo, h, hw, hf, lod); gs = max(g, 0.) * E - (drop if la < cut else 0.)
                        if r - 1 - gs <= 0: b_ = m
                        else: a_ = m
                    t = b_; x = C[0] + t * dx; y = C[1] + t * dy; z = C[2] + t * dz; r = math.sqrt(x * x + y * y + z * z); al = r - 1; la = math.asin(z / r) * rad; lo = math.atan2(y, x) * rad; g = ground(la, lo, h, hw, hf, lod); hit = 1
                    if drop > 1e-5 and la >= cut and la < cut + .035 and al < max(g, 0.) * E - 2.5e-5: hit = 2
                    if la < cut and drop > 1e-5: hit = 3
                    break
                st = max(px * t * .8, min(gap * .42, .03))
                if cloud > .01 and al < 13500 * CE and tau > .02 and not (south and drop > .003):
                    cx = (lo + 98) * 22 - .5; cyy = (4 - la) * 22 - .5
                    if cx > 0 and cyy > 0 and cx < ca.shape[1] - 1 and cyy < ca.shape[0] - 1:
                        a = bil(ca, cx, cyy)
                        if a > .02:
                            tt = max(bil(ct, cx, cyy) * CE, gs + 350 * CE)
                            if al < tt:
                                lay = 700 * CE; st = min(st, lay * .5); op = 1 - math.exp(-a * a * 3.4 * cloud * st / lay); v = bil(cb, cx, cyy); lit = .10 + 1.02 * v; s_ = ss(al, tt - 2.2 * lay, tt); lit *= .72 + .28 * s_
                                cr += tau * op * (52 + 184 * lit); cg += tau * op * (60 + 172 * lit); cbl += tau * op * (112 + 132 * lit); tau *= 1 - op
                            else: st = min(st, max((al - tt) * .6, 350 * CE))
                    else: st = min(st, .02)
                if (wet > .001 or low > .001) and not south and la < cut + 13 and tau > .02:
                    m_ = al / E
                    if wet > .001 and lo > -69.5 and m_ < 11500 and la < cut + 9: st = min(st, 190. * E)
                    if low > .001 and lo < -70. and m_ < 2600: st = min(st, 80. * E)
                    if m_ < 10800 and m_ > 300 and (m_ < 1500 or (lo > -67.8 and wet > .001)):
                        dl = dens(N3, la, lo, m_, wet, low, tm, cut); far_ = m_ < 1500; st = min(st, (55. if far_ and low > .001 and lo < -70. else 170.) * E)
                        if dl > .004:
                            sm_ = 170. if far_ else 620.; sh_ = dens(N3, la - .06, lo - (.05 if far_ else .20), m_ + sm_, wet, low, tm, cut); sh2 = dens(N3, la - .1, lo - (.1 if far_ else .42), m_ + sm_ * 2.3, wet, low, tm, cut); lt = math.exp(-1.25 * sh_ - .95 * sh2); op = 1 - math.exp(-dl * st / E / (120. if far_ else 330.)); bs = 0. if far_ else .16 * (1 - ss(m_, 3200., 5200.)); lt = max(lt - bs, 0.) * (.80 if far_ else .94)
                            cr += tau * op * (78 + 176 * lt); cg += tau * op * (84 + 160 * lt); cbl += tau * op * (142 + 106 * lt); tau *= 1 - op
                    elif m_ >= 10800: st = min(st, max((m_ - 10800) * E, 200 * E))
                if drop > 1e-5 and (south or abs(la - cut) < 1.2): st = min(st, max(abs(la - cut) / rad * .7, px * t * .5))
                tp = t; t += st
                if t > tend or tau < .015: break
            rr = 0.; gg = 0.; bb = 0.
            if hit == 1 or hit == 3:
                k = inbox(la, lo); X_ = (lo + 100) * 40 - .5; Y_ = (14 - la) * 40 - .5; Xw = (lo + 180) * 10 - .5; Yw = (90 - la) * 10 - .5; q0 = q1 = q2 = 0.; qf = infine(la, lo) * lod
                if k > 0: q0 = k * bil3(col, X_, Y_, 0); q1 = k * bil3(col, X_, Y_, 1); q2 = k * bil3(col, X_, Y_, 2)
                if k < 1: q0 += (1 - k) * bil3(colw, Xw, Yw, 0); q1 += (1 - k) * bil3(colw, Xw, Yw, 1); q2 += (1 - k) * bil3(colw, Xw, Yw, 2)
                if qf > 0: Xf = (lo + 82) * 160 - .5; Yf = (-8 - la) * 160 - .5; q0 = q0 * (1 - qf) + qf * bil3(cf, Xf, Yf, 0); q1 = q1 * (1 - qf) + qf * bil3(cf, Xf, Yf, 1); q2 = q2 * (1 - qf) + qf * bil3(cf, Xf, Yf, 2)
                if g > 0:                                             # low gold sun, violet sky light, and shadows thrown by the ranges
                    ep = max(t * px * rad * .9, .0065 if qf > .5 else .026); cl = max(math.cos(la / rad), .2); mm = 2 * ep / rad
                    nx = -(max(ground(la, lo + ep / cl, h, hw, hf, lod), 0.) - max(ground(la, lo - ep / cl, h, hw, hf, lod), 0.)) * E / mm; ny = -(max(ground(la + ep, lo, h, hw, hf, lod), 0.) - max(ground(la - ep, lo, h, hw, hf, lod), 0.)) * E / mm
                    m = 1 / math.sqrt(nx * nx + ny * ny + 1); sh = max((nx * sun[0] + ny * sun[1] + sun[2]) * m, 0.); sv = shadow(la, lo, g * E + 60 * E, E, h, hw, hf, lod, sun, .34); d_ = sh * sv * 1.42; am_ = .15 + .22 * m; bo = .10 * max(-nx * m * .8 + .2, 0.)
                    q0 *= d_ * 1.16 + am_ * .78 + bo; q1 *= d_ * .96 + am_ * .80 + bo * .8; q2 *= d_ * .74 + am_ * 1.45 + bo
                else: sx = k * bil(gx, X_, Y_); sy = k * bil(gy, X_, Y_); m = 1 / math.sqrt(25 * (sx * sx + sy * sy) + 1); li = .86 + .5 * ((-5 * sx * sun[0] - 5 * sy * sun[1] + sun[2]) * m - sun[2]); q0 *= li; q1 *= li; q2 *= li
                if hit == 3: fd = math.exp(-drop * 90); q0 *= fd; q1 *= fd; q2 *= fd
                ux = x / r; uy = y / r; uz = z / r; vis = max(-(dx * ux + dy * uy + dz * uz), .03); am = (1 - math.exp(-.050 / vis)) * .85; ff = 1 - math.exp(-max(t - near, 0.) * haze); am = am + (1 - am) * ff
                q0 = q0 * (1 - am) + 86 * am; q1 = q1 * (1 - am) + 84 * am; q2 = q2 * (1 - am) + 176 * am; rr = q0 * dim; gg = q1 * dim; bb = q2 * dim; dep[j, i] = t
            elif hit == 2:
                d = (max(g, 0.) * E - al); dm = -al / E; X_ = (lo + 100) * 40 - .5; Y_ = (14 - la) * 40 - .5; dep[j, i] = t
                if g < 0 and al < 0 and al > g * E:                    # the cut face of the sea, coldest at the coast
                    u = -al / E; near = ss(lo, -80., -70.6); q = math.exp(-u / 1500.); rr = 14 + 36 * q * near + 10 * q; gg = 28 + 104 * q * near + 26 * q; bb = 76 + 150 * q * near + 60 * q; ed = math.exp(-u / 90.); rr += 70 * ed; gg += 120 * ed; bb += 150 * ed
                else:                                                  # the cut face of the land
                    u = d / E if g > 0 else (g * E - al) / E; dry = ss(-lo, 65.5, 68.5); q = math.exp(-u / 2300.)
                    wv = 520 * n3(N3, lo * 1.1 + 5, la, 3.3) + 210 * n3(N3, lo * 4.3, la, 7.7); st_ = (u + wv) / 430.; bd = n3(N3, 3.5, 9.5, st_) * .65 + n3(N3, 11.5, 2.5, st_ * 2.7) * .35; gr = n3(N3, lo * 34., u / 45., 5.5); lt = (.44 + .95 * bd + .22 * (gr - .5)) * (.30 + .85 * q)
                    rr = 14 + (178 * dry + 92 * (1 - dry)) * lt; gg = 11 + (98 * dry + 92 * (1 - dry)) * lt; bb = 26 + (78 * dry + 104 * (1 - dry)) * lt; ed = math.exp(-u / 55.) * (1. if g > -200 else 0.); rr += 170 * ed; gg += 128 * ed; bb += 80 * ed
                fd = ss(al, deep, deep * .25); rr = rr * fd + 10 * (1 - fd); gg = gg * fd + 8 * (1 - fd); bb = bb * fd + 20 * (1 - fd); rr *= dim; gg *= dim; bb *= dim
            if hit == 3 and drop > .05: hit = 0; dep[j, i] = 99.
            if hit == 0: rr = gg = bb = -1.
            out[j, i, 0] = rr * tau + cr if hit else cr; out[j, i, 1] = gg * tau + cg if hit else cg; out[j, i, 2] = bb * tau + cbl if hit else cbl; cov[j, i] = 1. if hit else 1 - tau
@nb.njit(parallel=True, fastmath=True, cache=True)
def march(w, hh, sc, fl, cy, C, F, R, U, h, hw, col, colw, hf, cf, gx, gy, ca, cb, ct, ex, cex, cut, drop, sun, cloud, dim, warm, cold, px, N3, wet, low, tm, near, haze):
    out = np.zeros((hh, w, 3), np.float32); dep = np.full((hh, w), 99., np.float32); cov = np.zeros((hh, w), np.float32)
    for j in nb.prange(hh): row(j, out, dep, cov, w, hh, sc, fl, cy, C, F, R, U, h, hw, col, colw, hf, cf, gx, gy, ca, cb, ct, ex, cex, cut, drop, sun, cloud, dim, warm, cold, px, N3, wet, low, tm, near, haze)
    return out, dep, cov
@lru_cache(None)
def noise():
    from scipy.ndimage import gaussian_filter
    n = gaussian_filter(np.random.default_rng(8).random((64, 64, 64)), .55, mode='wrap'); r = np.argsort(np.argsort(n.ravel())) / n.size; return r.reshape(n.shape).astype(f)
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(4600, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(4600) ** 5
def sky(cam, sc, void=False):
    w, h = int(W * sc), int(H * sc); X, Y = np.meshgrid(((np.arange(w) + .5) / sc - 540) / cam.f, (cam.cy - (np.arange(h) + .5) / sc) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; per = np.sqrt(np.maximum(cc - b * b, 1e-9)); lim = np.where(b < 0, np.maximum(per - 1, 0), math.sqrt(cc) - 1 + np.maximum(b, 0) * .8).astype(f); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    s = np.ones((h, w, 3), f) * (A(13, 10, 26) * (1 - yy) + A(20, 16, 38) * yy); v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * sc, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * sc; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 760 + 40; s += cv2.GaussianBlur(st, (0, 0), .75 * sc)[..., None] * A(1, .94, 1)
    s += np.exp(-lim / .009)[..., None] * A(148, 132, 246) * .95 + np.exp(-lim / .05)[..., None] * A(66, 48, 128) * .9
    if void: k = np.clip((1 - per) * 400, 0, 1)[..., None] * (b < 0)[..., None]; s = s * (1 - k) + A(10, 8, 20) * k
    return s.astype(f)
def earth(cam, ex=18., cloud=None, amt=1., cut=-99., drop=0., sun=(-.74, .34, .50), dim=1., cex=None, warm=1., wet=0., low=0., tm=0., fine=7., haze=0.):
    D = data(); sc = SS; w, h = int(W * sc), int(H * sc); z = np.zeros((2, 2), f); a, b, t = cloud if cloud is not None else (z, z, z); sn = np.array(sun) / np.linalg.norm(sun)
    r = min(fine / ex, 1.); hm = relief(D['h'], D['hb'], r); hwm = relief(D['hw'], D['hwb'], r); hfm = relief(D['hf'], D['hfb'], r)
    o, dep, cov = march(w, h, sc, cam.f, float(cam.cy), cam.c, cam.F, cam.R, cam.U, hm, hwm, D["c"], D["cw"], hfm, D["cf"], D["gx"], D["gy"], a, b, t, float(ex), float(cex or ex), float(cut), float(drop), sn, float(amt if cloud is not None else 0), float(dim), float(warm), 1., 1 / (cam.f * sc), noise(), float(wet), float(low), float(tm), float(cam.dist * 1.1), float(haze))
    m = cov[..., None]; o = o + sky(cam, sc, drop > 1e-5) * (1 - m); return cv2.resize(o, (W, H), interpolation=cv2.INTER_AREA), cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
