"""tops.py: the storm as a real surface with height, not a flat picture. Cloud-top temperature gives the height (colder is higher), the Moon of 3 October 2026 lights it
(bearing 64, 28 degrees up at 2:16am) with cast shadows, and GOES-19's flashes light it from inside, each drawn as a branching channel through the pixels it lit, in the order it lit them.
    cloud(h, flashes, ...) -> layer for land.render (it has .march)   |   exposure(h) -> every flash up to hour h, added up like a long exposure"""
import math, os
from functools import lru_cache
import cv2, numpy as np
import cloud as C, land as G
f32 = np.float32; A = lambda *c: np.array(c, f32); sm = C.sm; Q = 300; LAPSE = (7.0, 12.2, -74.0, -69.4); SHARP = (5.3, 12.6, -75.3, -68.0); KM = 111.32 / Q; UP, UPS = 1.9, 1.35
bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
def wide_blur(a, s):
    """a big soft blur, done small"""
    k = max(int(s / 4), 1); h, w = a.shape; return cv2.resize(bl(cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA), s / k), (w, h), interpolation=cv2.INTER_LINEAR)
def shape(B): return int(round((B[1] - B[0]) * Q)), int(round((B[3] - B[2]) * Q))
# ---- billows finer than the ten-minute pictures can show: rounded heads, carried along by the cloud's own motion
@lru_cache(None)
def heads():
    g = np.random.default_rng(3); n = 1024; o = 0; yy, xx = np.mgrid[0:n, 0:n].astype(f32)
    for r, w in ((30, 1.0), (15, .55), (7.5, .30)):
        m = int((n / r) ** 2 * .9); p = np.full((n, n), 255, np.uint8); pts = g.integers(0, n, (m, 2)); big = np.full((3 * n, 3 * n), 255, np.uint8)
        for dy in (0, n, 2 * n):
            for dx in (0, n, 2 * n): big[pts[:, 1] + dy, pts[:, 0] + dx] = 0
        d = cv2.distanceTransform(big, cv2.DIST_L2, 5)[n:2 * n, n:2 * n] / r; o = o + w * np.sqrt(np.clip(1 - (d / 1.05) ** 2, 0, 1))
    o = np.tile(o, (2, 2)); o = bl(o, .8)[n // 2:n // 2 + n, n // 2:n // 2 + n]; return ((o - o.mean()) / o.std()).astype(f32)
def crop(a, B, inter=cv2.INTER_CUBIC):
    """from cloud.py's ten-minute grid to a box at 300 a degree"""
    h, w = shape(B); q = C.Q / Q; return cv2.warpAffine(a, np.array([[q, 0, (B[2] - C.BOX[2]) * C.Q + q / 2 - .5], [0, q, (C.BOX[1] - B[1]) * C.Q + q / 2 - .5]], f32), (w, h), flags=inter | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
def height(T): c = np.clip((14 - T) / 96, 0, 1.12); return 16.5 * c ** .85 + 5.0 * sm(T, -66, -90)
def even(T, sizes):
    """fine relief of the tops with each size of lump evened out"""
    r = 0
    for s, w, fl in sizes: d = bl(T, s * .5) - bl(T, s * 2.2); r = r - w * np.clip(d / (np.sqrt(wide_blur(d * d, s * 8)) + fl) / 1.5, -1.6, 1.6)
    return r
FINE = {}
@lru_cache(2)
def body(h):
    """height and cover at hour h; h None: the sharp picture of 06:16"""
    if h is None:
        T, F, q = C.fine(); y0, x0 = int((F[1] - SHARP[1]) * q), int((SHARP[2] - F[2]) * q); hh, ww = shape(SHARP); T = bl(T[y0:y0 + hh, x0:x0 + ww], .6); al = sm(T, 6, -26); yy, xx = np.mgrid[0:hh, 0:ww].astype(f32); w = 9 * bl(np.random.default_rng(1).normal(0, 1, (hh, ww)).astype(f32), 14) * 25; xx, yy = xx + w, yy + np.roll(w, 300, 1); v = T - wide_blur(T, 14); rough = .10 + .90 * sm(np.sqrt(wide_blur(v * v, 14)), 1.0, 5.5); H = height(bl(T, 3.2)) + al * (even(bl(T, .8), ((2.2, .26, 1.0), (5, .55, 1.2), (12, .8, 1.6))) * rough + (.62 * cv2.remap(heads(), xx % 1024, yy % 1024, 1, borderMode=cv2.BORDER_WRAP) + .20 * cv2.remap(heads(), xx * 2.3 % 1024, yy * 2.3 % 1024, 1, borderMode=cv2.BORDER_WRAP)) * (.22 + .78 * rough)) * sm(bl(T, 3), -8, -42)
    else:
        T = crop(C.temp(h), LAPSE); al = sm(T, 0, -34); hh, ww = T.shape; H0 = irs = C.irs()[0]; i = int(np.clip(np.searchsorted(irs, h, "right") - 1, 0, len(irs) - 2)); fl = crop(C.flow(i)[0][..., 0], LAPSE, 1) * 2, crop(C.flow(i)[0][..., 1], LAPSE, 1) * 2; yy, xx = np.mgrid[0:hh, 0:ww].astype(f32); D = 0; P = .5
        for ph in (0., .5):
            a = h / P + ph; k = math.floor(a); u = a - k; w = 1 - abs(2 * u - 1); s = (u - .5) * P / (1 / 6); D = D + w * cv2.remap(heads(), (xx - fl[0] * s + 389 * k + 200 * ph) % 1024, (yy - fl[1] * s + 211 * k) % 1024, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); D = D + w * .42 * cv2.remap(heads(), ((xx - fl[0] * s) * 2.7 + 97 * k) % 1024, ((yy - fl[1] * s) * 2.7 + 311 * k + 90 * ph) % 1024, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        FINE[h] = D; [FINE.pop(q) for q in list(FINE)[:-3]]
        rough = .10 + 1.0 * sm(bl(T, 3) - wide_blur(T, 26), 3, -9); H = height(bl(T, 3.0)) + al * (even(T, ((6, .5, 1.6), (15, .7, 2.2))) + .50 * D * np.maximum(rough, .22))
    e = np.minimum(np.minimum(np.arange(hh), np.arange(hh)[::-1])[:, None], np.minimum(np.arange(ww), np.arange(ww)[::-1])[None]); al = al * sm(e, 2, 90 if h is not None else 260); return np.maximum(H, 0) * sm(al, .02, .5), al.astype(f32)
@lru_cache(1)
def grain():
    """the sharp picture's own fine detail, as light and shade"""
    T, F, q = C.fine(); y0, x0 = int((F[1] - SHARP[1]) * q), int((SHARP[2] - F[2]) * q); hh, ww = shape(SHARP); T = bl(T[y0:y0 + hh, x0:x0 + ww], .5); return even(T, ((1.0, .55, .6), (2.4, .50, .8), (8, .35, 1.6))).astype(f32)
@lru_cache(2)
def relief(h):
    """slopes, hollows and moonlight for that surface"""
    H, al = body(h); Z = (H * (UPS if h is None else UP)).astype(f32); gx, gy = cv2.Sobel(Z, cv2.CV_32F, 1, 0, scale=.125) / KM, cv2.Sobel(Z, cv2.CV_32F, 0, 1, scale=.125) / KM; n = np.sqrt(1 + gx * gx + gy * gy); a, e = math.radians(64), math.radians(28); s = (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)); L = np.maximum((-gx * s[0] - gy * s[1] + s[2]) / n + .16, 0) / 1.16      # cloud passes light through, so its shaded sides are soft
    hh, ww = Z.shape; m = np.full((hh // 2, ww // 2), -9., f32); z2 = cv2.resize(Z, (ww // 2, hh // 2), interpolation=cv2.INTER_AREA); y, x = np.mgrid[0:hh // 2, 0:ww // 2].astype(f32); r = 1.
    while r < 42: m = np.maximum(m, cv2.remap(z2, x + math.sin(a) * r, y - math.cos(a) * r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - r * 2 * KM * math.tan(e)); r *= 1.13
    sh = 1 - .60 * sm(bl(cv2.resize(m, (ww, hh)), 3.0) - Z, .0, 2.6); hol = np.clip((Z - bl(Z, 5)) / 2.2, -1, 1) * .5 + np.clip((Z - wide_blur(Z, 22)) / 5, -1, 1) * .5; return gx.astype(f32), gy.astype(f32), n.astype(f32), (L * sh).astype(f32), hol.astype(f32)
# ---- flashes as branching channels
def tree(la, lo, g):
    """join the pixels one flash lit, nearest first in time, by crooked lines. la, lo in time order -> segments [(i, points)]"""
    o = []; par = {}; P = np.stack([lo * math.cos(math.radians(9.6)), la], 1)
    for i in range(1, len(P)):
        d = np.hypot(*(P[:i] - P[i]).T); j = int(np.argmin(d))
        if d[j] > .45: continue
        par[i] = j; a, b = P[j], P[i]; q = [a, b]; amp = .25
        for _ in range(max(1, min(6, int(math.log2(max(d[j] / .0045, 2)))))):
            z = [q[0]]
            for u, v in zip(q, q[1:]): w = v - u; z += [(u + v) / 2 + np.array([-w[1], w[0]]) * g.normal(0, amp), v]
            q = z
        o.append((i, np.array(q), i))
        if d[j] > .03 and g.random() < .8:                                      # a short side branch
            k = g.integers(1, max(len(q) - 1, 2)); w = (b - a) * g.uniform(.25, .6); t = g.choice([-1, 1]) * g.uniform(.5, 1.1); w = np.array([w[0] * math.cos(t) - w[1] * math.sin(t), w[0] * math.sin(t) + w[1] * math.cos(t)]); r = [q[k]]
            for _ in range(5): r.append(r[-1] + w / 5 + g.normal(0, .12, 2) * np.hypot(*w) / 2)
            o.append((i, np.array(r), -1))
    n = np.ones(len(P))                                                        # how much of the flash each piece feeds: the trunk is what the rest grew from
    for i in sorted(par, reverse=True): n[par[i]] += n[i]
    top = max(n[1:].max(), 1) if len(n) > 1 else 1; return [(i, q, .10 if k < 0 else .13 + .87 * (n[k] / top) ** .75) for i, q, k in o]
@lru_cache(4000)
def grown(i, most=90):
    """flash i: when each pixel lit (s), and its channel. The pixels are about 8 km across, so each flash is set somewhere inside its own"""
    T, la, lo, e, _ = C.ev(); o, at = C.order(); j = o[at[i]:at[i + 1]]; j = j[np.argsort(T[j], kind="stable")]; g = np.random.default_rng(i)
    if len(j) > most: j = np.sort(g.choice(j, most, replace=False, p=e[j] / e[j].sum())) if (e[j] > 0).sum() >= most else j[:most]; j = j[np.argsort(T[j], kind="stable")]
    sh = g.normal(0, .045, 2); a, b = la[j] + sh[0] + g.normal(0, .034, len(j)), lo[j] + sh[1] + g.normal(0, .034, len(j)); return T[j] - T[j[0]], e[j], tree(a, b, g)
def ink(m, B, pts, v, th=1): p = np.stack([(pts[:, 0] / math.cos(math.radians(9.6)) - B[2]) * Q, (B[1] - pts[:, 1]) * Q], 1); cv2.polylines(m, [np.round(p * 16).astype(np.int32)], False, float(v), th, cv2.LINE_AA, 4)
def channels(t, H, B):
    """the channels alight at film time t, for picked flashes H = [(when, flash, how slowed)]"""
    m = np.zeros(shape(B), np.uint8); o = np.zeros(shape(B), f32); any_ = False
    for a, i, slow in H:
        d = t - a
        if not 0 <= d < 1.7: continue
        tm, e, S = grown(i); f = pulse(d, i)
        if f < .02: continue
        m[:] = 0
        for k, p, w in sorted(S, key=lambda s: s[2]):
            q = d - tm[k] * slow
            if q >= 0: ink(m, B, p, 255 * w * min(1, .55 + .45 * math.exp(-q / .16)), 2 if w > .80 else 1)
        o += m.astype(f32) / 255 * f; any_ = True
    return o if any_ else None
def pulse(d, i):
    """several quick strokes, then a fade"""
    g = np.random.default_rng(i + 7); o = 0; t = 0.
    for k in range(int(g.integers(2, 5))): o = max(o, (1 if k == 0 else g.uniform(.45, .95)) * (0 if d < t else min((d - t) / .02 + .4, 1) * math.exp(-(d - t) / (.10 if k < 2 else .17)))); t += g.uniform(.06, .17)
    return o
def lamp(t, H, B):
    """soft light from those same flashes"""
    T, la, lo, e, n = C.ev(); o, at = C.order(); m = 0
    for a, i, slow in H:
        d = t - a
        if not 0 <= d < 1.7: continue
        j = o[at[i]:at[i + 1]]; k = (T[j] - T[j].min()) * slow <= d; w = e[j[k]] ** .8; m = m + C.splat(la[j[k]], lo[j[k]], w / max(w.sum(), 1) * min(C.flashes()[2][i] ** .5 / 14, 3.2)) * pulse(d, i)
    if np.isscalar(m): return None
    h, w = shape(B); a = 60 / Q; return lambda s: cv2.warpAffine(bl(m.astype(f32), s), np.array([[a, 0, (B[2] - C.BOX[2]) * 60 + a / 2 - .5], [0, a, (C.BOX[1] - B[1]) * 60 + a / 2 - .5]], f32), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
@lru_cache(8)
def thin_(h, w): n = cv2.resize(np.random.default_rng(5).normal(0, 1, (h // 14, w // 14)).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC); return np.clip(.55 + .75 * n, .0, 1.6)          # the channel shows only where the cloud over it is thin
def layer(B, Z, col, al, top, steps=44):
    """rays meet the surface: march down through the storm's height, then close in"""
    lon = lambda x: ((G.LO0 + x / G.K - B[2]) * Q - .5).astype(f32); mb = G.merc(G.LA0)
    def lat(y): return ((B[1] - np.degrees(np.arctan(np.sinh(np.radians(y / G.K + mb))))) * Q - .5).astype(f32)
    def march(P, d):
        dz = np.minimum(d[2], -.02); at = lambda t: (P[0] + d[0] * t, P[1] + d[1] * t, P[2] + dz * t); r2 = lambda x, y: ((x - P[0]) ** 2 + (y - P[1]) ** 2) / (2 * G.RE); t0, t1 = np.maximum((P[2] - top) / -dz, 0), P[2] / -dz; lo = t0.copy(); hi = t1.copy(); done = np.zeros(lo.shape, bool)
        def under(t): x, y, z = at(t); return z - r2(x, y) < cv2.remap(Z, lon(x), lat(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for k in range(1, steps + 1): t = t0 + (t1 - t0) * (k / steps); u = under(t) & ~done; hi[u] = t[u]; done |= u; lo = np.where(done, lo, t)
        for _ in range(6): m = (lo + hi) / 2; u = under(m); hi = np.where(u, m, hi); lo = np.where(u, lo, m)
        x, y, _ = at(hi); X, Y = lon(x), lat(y); f = lambda a: np.maximum(cv2.remap(a, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0); return f(col), np.minimum(f(al), .995) * done, hi
    return march
MOONC, SKYC = A(.165, .215, .270), A(.022, .044, .078)
def cloud(h, t=0., H=(), amb=None, moon=.62, gain=1., cover=1., sharp=False, chan=1., soft=0.):
    """the whole storm layer. H: flashes to show at film time t"""
    B = SHARP if sharp else LAPSE; key = None if sharp else h; Hh, al = body(key); gx, gy, n, L, hol = relief(key); warm = np.clip(Hh / 14, 0, 1); ao = np.clip(.72 + .55 * hol, .15, 1.3); tx = np.clip(1 + .42 * grain(), .35, 1.9) if sharp else np.clip(1 + .13 * FINE[h], .55, 1.5); L, hol, tx = (L * (1 - soft) + wide_blur(L, 7) * soft, hol * (1 - .5 * soft), tx * (1 - .75 * soft) + .75 * soft) if soft > 0 else (L, hol, tx); col = (L * tx * (.35 + .65 * warm))[..., None] * MOONC * 1.65 * moon + (ao * tx * (.55 + .45 * warm))[..., None] * SKYC * moon
    lit = lamp(t, H, B); bg = 0 if amb is None else amb
    if lit is not None:
        a, b, c = lit(1.5), lit(4.2), lit(11.); a, b, c = [np.maximum(v, 0) for v in (a * 26, b * 80, c * 260)]; tot = a * .5 + b * .8 + c * 1.0; lx, ly = cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125); m = np.sqrt(lx * lx + ly * ly) + 1e-4; face = -(gx * lx + gy * ly) / m / n                      # + where the slope faces the flash
        tex = np.clip(.62 - .50 * hol + .42 * face, .05, 1.9) * tx * (.45 + .55 / n); x = tot * gain; x = .62 * x / (1 + .80 * x) * tex; col = col + x[..., None] * A(.30, .50, .86) + (x * x)[..., None] * A(.16, .17, .14)
        ch = channels(t, H, B)
        if ch is not None: tn = thin_(*hol.shape); k = (bl(ch, .6) * 3.2 * np.clip(tn - .12, .06, 1.3) + bl(ch, 2.6) * 1.9 * np.clip(tn, .35, 1.2) + bl(ch, 9) * 4.2) * np.clip(1 - .45 * hol, .35, 1.4) * (.5 + .5 * tx) * chan * gain; k = k / (1 + .40 * k); col = col + k[..., None] * A(.80, .92, 1.06) * .74      # trunk and branches, seen through the cloud
    col = (col + bg).astype(f32); f = lambda *_: None; f.march = layer(B, (Hh * (UPS if sharp else UP)).astype(f32), col, (al * cover).astype(f32), 23 * UP); return f

# ---- the long exposure: every flash of the night
def lakeflash():
    s, z, E, la, lo = C.flashes(); return s / 3600, la, lo, E
@lru_cache(None)
def inlake():
    """which flashes began over the lake: the same count as on screen (compose.laketimes)"""
    import lights as L; F = L.fl(); return np.sort(F[:, 0])
def share(a):
    k, near, E = a; cv2.setNumThreads(1); o = np.zeros(shape(LAPSE), f32); m = np.zeros(shape(LAPSE), np.uint8)
    for c, i in enumerate(k):
        m[:] = 0 if c % 3 == 0 else m; w = (.05 + .95 * np.random.default_rng(int(i)).random() ** 5) * min(1., .45 + E[c] ** .5 / 30) * (1. if near[c] < 1 else .35)
        for _, pts in grown(int(i), 13)[2]: ink(m, LAPSE, pts, 255 * w)
        if c % 3 == 2 or c == len(k) - 1: o += m
    return o / 255
@lru_cache(None)
def bins(n=24):
    """the night's channels in n equal shares of the count, oldest first, on LAPSE at 300 a degree"""
    p = f"{C.D}/bins{n}.npz"
    if not os.path.exists(p):
        h, la, lo, E = lakeflash(); near = np.hypot((lo + 71.5) / .95, (la - 9.75) / 1.05); k = np.flatnonzero((la > LAPSE[0]) & (la < LAPSE[1]) & (lo > LAPSE[2]) & (lo < LAPSE[3]) & (E > 4) & (h > .5) & (h < 12)); k = k[np.argsort(h[k])]; o = np.zeros((n, *shape(LAPSE)), np.float16)
        from multiprocessing import Pool
        with Pool(7) as P:
            for q, a in enumerate(P.imap(share, [(c, near[c], E[c]) for c in np.array_split(k, n)])): o[q] = a
        np.savez_compressed(p, b=o)
    return np.load(p)["b"]
@lru_cache(None)
def full(): return float(np.percentile(np.sum(bins().astype(f32), 0), 99.7))
def exposure(u):
    """u 0 to 1: how much of the night has been added up -> layer with .march, laid at cloud height over the dark lake"""
    b = bins(); n = len(b); w = np.clip(u * n - np.arange(n), 0, 1); a = np.tensordot(w.astype(f32), b.astype(f32), 1); new = np.tensordot((np.exp(-((np.arange(n) - u * n + .5) / 1.0) ** 2) * (u < 1)).astype(f32), b.astype(f32), 1); top = full(); far = wide_blur(a, 18); v = np.log1p(a * 1.5) / np.log1p(top * 1.5); s = np.log1p(far * 1.5) / np.log1p(top * 1.5)      # a photographer's exposure: the busiest places hold back, single channels still show
    line = np.clip(v * (.55 + .9 * np.clip(a / (far + .25) - .35, 0, 2.4)), 0, 1.6); p = np.clip(line, 0, 1.4)[..., None]; x = p ** 1.7 * A(1.10, .66, .24) * .58 + p ** 5 * A(.50, .56, .60) * .34 + (s ** 2.2)[..., None] * A(.52, .25, .07) * .42 + (wide_blur(s, 40) ** 1.6)[..., None] * A(.16, .12, .12) * .30 + (np.log1p(new * .5)[..., None] * A(.5, .66, .9) + np.log1p(wide_blur(new, 5) * .5)[..., None] * A(.3, .5, .85)) * .45
    return x.astype(f32)
def laid(x, z=12.):
    """light painted at one height, added to whatever is beneath"""
    B = LAPSE; f = lambda *_: None
    def march(P, d): t = (P[2] - z) / np.maximum(-d[2], .02); X, Y = P[0] + d[0] * t, P[1] + d[1] * t; la = np.degrees(np.arctan(np.sinh(np.radians(Y / G.K + G.merc(G.LA0))))); return np.maximum(cv2.remap(x, ((G.LO0 + X / G.K - B[2]) * Q - .5).astype(f32), ((B[1] - la) * Q - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0)
    f.light = march; return f

if __name__ == "__main__": bins(); print("full", full())
