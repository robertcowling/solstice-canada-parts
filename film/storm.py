"""storm.py: Lake Maracaibo from space on the night of 2-3 October 2026.
Real cloud (GOES-19 infrared: colder tops stand higher) drawn as a solid, lit from inside by the real lightning flashes (GOES-19 GLM: real places and times).
The forks inside each glow are drawn, and cloud heights are stretched VX times. render(cam, T, L, F) -> uint8."""
import math, os
from functools import lru_cache
import cv2, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); W, H = 1080, 1920; r = math.radians; f32 = np.float32; A3 = lambda *c: np.array(c, f32)
BOX = dict(world=(-180, 180, -90, 90), ven=(-80, -64, 4, 16), mar=(-74, -69, 7.5, 12.5)); NEAR, FAR = (5, 15, -78, -66), (-58, 58, -136, -14); Q = 120; VX = 2.6; KM = 1 / 6371; TOP = 17 * KM * VX
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def pt(la, lo): return np.array([math.cos(r(la)) * math.cos(r(lo)), math.cos(r(la)) * math.sin(r(lo)), math.sin(r(la))])
def enu(la, lo): return np.array([-math.sin(r(lo)), math.cos(r(lo)), 0]), np.array([-math.sin(r(la)) * math.cos(r(lo)), -math.sin(r(la)) * math.sin(r(lo)), math.cos(r(la))]), pt(la, lo)
def project(cam, v): c, R, U, F, f, cy = cam; q = v - c; z = q @ F; return W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z, bool(z > 0 and (c - v) @ v > 0)
@lru_cache(None)
def noise(n, s, seed):
    a = np.random.default_rng(seed).standard_normal((n, n)).astype(f32); k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]); a = np.fft.irfft2(np.fft.rfft2(a) * np.exp(-(k * s * 6.283) ** 2 / 2) * (1 - np.exp(-(k * s * 22) ** 2 / 2))); return (a / a.std()).astype(f32)
def nz(n, u, v): return cv2.remap(n, (u % n.shape[1]).astype(f32), (v % n.shape[0]).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
@lru_cache(None)
def puffs(n=96):
    """A repeating block of rounded billows (n cubed), its slices laid out on one sheet so cv2 can read it."""
    fn = os.path.join(D, "puffs.npy")
    if os.path.exists(fn): return np.load(fn)
    from scipy.spatial import cKDTree
    g = np.random.default_rng(8); z, y, x = np.mgrid[0:n, 0:n, 0:n]; p = np.stack([x, y, z], -1).reshape(-1, 3) / n; v = 0
    for m, k in ((5, .60), (10, .27), (20, .13)):
        j = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3); d = cKDTree(((j + g.random(j.shape)) / m) % 1, boxsize=1).query(p)[0] * m; v = v + k * (1 - d)
    v = ((v - v.mean()) / v.std()).reshape(n, n, n).astype(f32); v = np.pad(v, ((0, 0), (1, 1), (1, 1)), mode="wrap"); N2 = n + 2; at_ = np.zeros((10 * N2, 10 * N2), f32)
    for i in range(n): at_[i // 10 * N2:(i // 10 + 1) * N2, i % 10 * N2:(i % 10 + 1) * N2] = v[i]
    np.save(f'{fn}.{os.getpid()}.npy', at_); os.replace(f'{fn}.{os.getpid()}.npy', fn); return at_
def n3(x, y, z, n=96):
    x, y, z = x % n, y % n, z % n; k = np.minimum(np.floor(z), n - 1); u = (z - k).astype(f32); k2 = (k + 1) % n; N2 = n + 2; g = lambda k: cv2.remap(puffs(), (k % 10 * N2 + 1 + x).astype(f32), (k // 10 * N2 + 1 + y).astype(f32), cv2.INTER_LINEAR); return g(k) * (1 - u) + g(k2) * u
@lru_cache(None)
def stars(): g = np.random.default_rng(5); v = g.normal(size=(6000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; return v, g.pareto(2.2, 6000) * .15 + .05

# ---- the ground
@lru_cache(None)
def tex(k):
    x0, x1, y0, y1 = BOX[k]; rd = lambda d: np.asarray(Image.open(f"{D}/{d}/{k}.jpg").convert("RGB")); day = rd("day").astype(f32); wa = np.clip((day[..., 2] - np.maximum(day[..., 0] * 1.35, day[..., 1] * 1.02) - 6) / 22, 0, 1); wa = cv2.GaussianBlur(cv2.medianBlur((wa * 255).astype(np.uint8), 5 if k != "world" else 3), (0, 0), .7)
    ng = rd("night"); lt = (cv2.GaussianBlur(np.clip((ng.astype(f32).max(-1) - 96) / 158, 0, 1) ** 2.2, (0, 0), 1.1 if k != 'world' else .6) * 255).astype(np.uint8); im = np.dstack([day.astype(np.uint8), wa]); lv = []
    for i in range(6): lv.append((im, lt)); z = (im.shape[1] // 2, im.shape[0] // 2); im = cv2.resize(im, z, interpolation=cv2.INTER_AREA); lt = cv2.resize(lt, z, interpolation=cv2.INTER_AREA)
    return lv, np.load(f"{D}/h_{k}.npz")["h"].astype(f32)
def ground(k, lon, lat, fp):
    lv, h = tex(k); x0, x1, y0, y1 = BOX[k]; q0 = lv[0][0].shape[1] / (x1 - x0); L = np.clip(np.log2(np.maximum(fp * q0, 1e-3)), 0, 5); c = lt = 0
    for i, (a, b) in enumerate(lv):
        w = np.clip(1 - np.abs(L - i), 0, 1).astype(f32)
        if w.max() <= 0: continue
        q = q0 / 2 ** i; x, y = ((lon - x0) * q - .5).astype(f32), ((y1 - lat) * q - .5).astype(f32); c = c + cv2.remap(a, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(f32) * w[..., None]; lt = lt + cv2.remap(b, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32) * w
    qh = h.shape[1] / (x1 - x0); e = cv2.remap(h, ((lon - x0) * qh - .5).astype(f32), ((y1 - lat) * qh - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); return c[..., :3] / 255, c[..., 3] / 255, lt / 255, e

# ---- the cloud, moved along its own motion between the ten-minute pictures
@lru_cache(None)
def ir(): z = np.load(f"{D}/ir.npz"); return z["t"], z["near"], z["far"]
@lru_cache(8)
def flow(k, i):
    a, b = ir()[1 + k][i], ir()[1 + k][i + 1]; g = lambda p, q: cv2.calcOpticalFlowFarneback(p, q, None, .5, 4, 25, 4, 7, 1.5, 0); return g(a, b), g(b, a)
def cloud(k, h):
    t = ir()[0]; i = int(np.clip(np.searchsorted(t, h, "right") - 1, 0, len(t) - 2)); u = float(np.clip((h - t[i]) / (t[i + 1] - t[i]), 0, 1)); A, B = ir()[1 + k][i], ir()[1 + k][i + 1]; fa, fb = flow(k, i); y, x = np.mgrid[0:A.shape[0], 0:A.shape[1]].astype(f32)
    w = lambda I, f, s: cv2.remap(I, x - f[..., 0] * s, y - f[..., 1] * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32); return (w(A, fa, u) * (1 - u) + w(B, fb, 1 - u) * u) / 255
def height(v, lo=.20): return sm(v, lo, .92) ** .85                       # 0 clear air, 1 the coldest tops
@lru_cache(None)
def grid(): h, w = (NEAR[1] - NEAR[0]) * Q, (NEAR[3] - NEAR[2]) * Q; y, x = np.mgrid[0:h, 0:w].astype(f32); return x, y
def near_maps(h, T):
    """height, shade and thickness of the cloud over the basin, 120 to a degree, with a little billow added below what the satellite can see."""
    v = cv2.resize(cloud(0, h), ((NEAR[3] - NEAR[2]) * Q, (NEAR[1] - NEAR[0]) * Q), interpolation=cv2.INTER_CUBIC); x, y = grid(); b = height(cv2.GaussianBlur(v, (0, 0), 1.6)); d = h * 9
    n = nz(noise(1024, 9, 1), x + d, y) * .5 + nz(noise(1024, 4.2, 2), x * 1.0 + d * 1.3, y) * .34 + nz(noise(1024, 1.9, 3), x + d * 1.6, y) * .2; b = np.clip(b + n * .085 * sm(b, .06, .45) * (1.15 - .55 * b), 0, 1.12)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125); s = np.clip(.60 + (gx * .8 + gy * .6) * 13, .04, 2.2); return np.dstack([b, s, cv2.GaussianBlur(b, (0, 0), 13)])
def far_maps(h): b = height(cloud(1, h), .22); b = np.clip(b + nz(noise(1024, 2, 4), *[a.astype(f32) for a in np.meshgrid(np.arange(b.shape[1]), np.arange(b.shape[0]))]) * .07 * sm(b, .1, .5), 0, 1); gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125); return np.dstack([b, np.clip(.85 + (gx * .8 + gy * .6) * 4, .15, 2.3)])

# ---- the lightning
@lru_cache(None)
def flashes(): z = np.load(f"{D}/flashes.npz"); return np.column_stack([z["t"], z["p"], z["e"], z["a"] * 1e6])
@lru_cache(4000)
def fork(seed, size):
    """A branching channel, as line pieces (x0, y0, x1, y1, brightness) in kilometres about the flash."""
    g = np.random.default_rng(seed); S = []
    def go(x, y, a, n, w):
        for _ in range(n):
            a += g.normal(0, .42); l = size * g.uniform(.05, .11); X, Y = x + l * math.cos(a), y + l * math.sin(a); S.append((x, y, X, Y, w)); x, y = X, Y; w *= .965
            if g.random() < .20 and w > .25: go(x, y, a + g.choice([-1, 1]) * g.uniform(.5, 1.1), max(2, n // 2), w * .6)
    a = g.uniform(0, 6.283); go(0, 0, a, 11, 1.); go(0, 0, a + math.pi + g.normal(0, .5), 9, .9); return np.array(S, f32)
def light_maps(items):
    """items: (lat, lon, strength, size km, seed) -> near light map (glow, channel, wide) at Q/2, Q, Q/4 and a far one."""
    h, w = (NEAR[1] - NEAR[0]) * Q, (NEAR[3] - NEAR[2]) * Q; g = np.zeros((h // 4, w // 4), f32); ch = np.zeros((h, w), f32); q = Q / 111.
    for la, lo, a, sz, sd in items:
        if not (NEAR[0] < la < NEAR[1] and NEAR[2] < lo < NEAR[3]) or a < .004: continue
        x, y = (lo - NEAR[2]) * Q, (NEAR[1] - la) * Q; xi, yi = int(x / 4), int(y / 4)
        if 0 <= xi < w // 4 and 0 <= yi < h // 4: g[yi, xi] += a * sz
        if False:
            p = fork(sd, sz); R = int(sz * 1.6 * q) + 3; x0, y0 = int(x) - R, int(y) - R
            if x0 < 0 or y0 < 0 or x0 + 2 * R >= w or y0 + 2 * R >= h: continue
            c = np.zeros((2 * R, 2 * R), np.uint8)
            for X0, Y0, X1, Y1, k in p: cv2.line(c, (int((X0 * q + x - x0) * 16), int((Y0 * q + y - y0) * 16)), (int((X1 * q + x - x0) * 16), int((Y1 * q + y - y0) * 16)), int(255 * min(k, 1)), 1, cv2.LINE_AA, 4)
            ch[y0:y0 + 2 * R, x0:x0 + 2 * R] += c.astype(f32) / 255 * a
    s = lambda k: cv2.GaussianBlur(g, (0, 0), k * q / 4); core = s(6) * (6 * q / 4) ** 2 * 6.283 * .11; mid = s(17) * (17 * q / 4) ** 2 * 6.283 * .050; wide = s(48) * (48 * q / 4) ** 2 * 6.283 * .014
    up = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC); return np.dstack([up(core), up(mid), up(wide), cv2.GaussianBlur(ch, (0, 0), .7) * 1.6])
def far_light(items):
    b = np.zeros(((FAR[1] - FAR[0]) * 10, (FAR[3] - FAR[2]) * 10), f32)
    for la, lo, a in items:
        x, y = int((lo - FAR[2]) * 10), int((FAR[1] - la) * 10)
        if 0 <= x < b.shape[1] and 0 <= y < b.shape[0]: b[y, x] += a
    return cv2.GaussianBlur(b, (0, 0), 1.0) * 6.3 + cv2.GaussianBlur(b, (0, 0), 3.2) * 14
def at(m, box, lon, lat): q = m.shape[1] / (box[3] - box[2]); return cv2.remap(m, ((lon - box[2]) * q - .5).astype(f32), ((box[1] - lat) * q - .5).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

@lru_cache(4000)
def bolt(seed, size):
    """One lightning channel in space: jagged pieces (x, y, z, x, y, z, brightness); kilometres across, heights from 0 (ground) to 1 (cloud top)."""
    g = np.random.default_rng(seed + 77); S = []
    def go(p, a, n, w, dz, l):
        for _ in range(n):
            for _ in range(3):
                b = a + g.normal(0, .75); q = p + np.array([l / 3 * math.cos(b), l / 3 * math.sin(b), dz / 3 + g.normal(0, .010)]); q[2] = np.clip(q[2], .0, .97); S.append((*p, *q, w)); p = q
            a += g.normal(0, .35); w *= .95
            if g.random() < .34 and w > .22: go(p.copy(), a + g.choice([-1, 1]) * g.uniform(.5, 1.2), max(2, n // 2), w * .55, dz * .6 + g.normal(0, .012), l * .8)
    a = g.uniform(0, 6.283); z = g.uniform(.74, .90); l = size * .085; go(np.array([0., 0., z]), a, 9, 1., .004, l); go(np.array([0., 0., z]), a + math.pi + g.normal(0, .5), 8, .9, .004, l)
    if g.random() < .42: k = S[int(g.integers(4, 40)) % len(S)]; go(np.array([k[0], k[1], k[2]]), g.uniform(0, 6.283), 10, 1., -z / 9., size * .085)       # and down to the lake
    return np.array(S)
def bolts(im, cam, items, zc, scale, gain):
    c, R, U, F, f, cy = cam; h, w = im.shape[:2]; m = np.zeros((h, w), f32); k = zc.shape[1] / w
    for la, lo, a, sz, sd in items:
        if sd is None or a < .05: continue
        p = bolt(sd, sz); e, n, u = enu(la, lo); P = (u + (p[:, [0]] * e + p[:, [1]] * n) * KM); P2 = (u + (p[:, [3]] * e + p[:, [4]] * n) * KM); P = P / np.linalg.norm(P, axis=1)[:, None] * (1 + p[:, [2]] * TOP * .85); P2 = P2 / np.linalg.norm(P2, axis=1)[:, None] * (1 + p[:, [5]] * TOP * .85); q, q2 = P - c, P2 - c; z, z2 = q @ F, q2 @ F; dd = np.linalg.norm(q, axis=1)
        if z.min() <= 0: continue
        x, y, x2, y2 = (W / 2 + f * (q @ R) / z) * scale, (cy - f * (q @ U) / z) * scale, (W / 2 + f * (q2 @ R) / z2) * scale, (cy - f * (q2 @ U) / z2) * scale; L_ = np.zeros((h, w), np.uint8)
        for i in range(len(p)):
            if not (0 < x[i] < w - 1 and 0 < y[i] < h - 1 and 0 < x2[i] < w - 1 and 0 < y2[i] < h - 1): continue
            deep = max(0., (dd[i] - float(zc[int(y[i] * k), int(x[i] * k)])) / (15 * KM)); vis = (.05 + .95 * math.exp(-deep)) * math.exp(-max(0., dd[i] - .075) / .05); b = p[i, 6]; cv2.line(L_, (int(x[i] * 16), int(y[i] * 16)), (int(x2[i] * 16), int(y2[i] * 16)), int(255 * min(1, b * vis)), max(1, round((2.6 if b > .8 else 1.6 if b > .4 else 1) * scale)), cv2.LINE_AA, 4)
        m += L_.astype(f32) / 255 * min(a * 1.5, 1.2)
    if m.max() <= 0: return im
    g = lambda s: cv2.GaussianBlur(m, (0, 0), s * scale); return im + ((g(.8) * 2.0)[..., None] * A3(1.7, 1.55, 2.0) + (g(5) * 2.6)[..., None] * A3(.75, .50, 1.35) + (g(24) * 5.0)[..., None] * A3(.40, .20, .85)) * gain

INK, VIO, HOT = A3(.010, .016, .028), A3(.62, .80, 1.12), A3(1.45, 1.45, 1.50)
def rays(cam, w, h, q):
    c, R, U, F, f, cy = cam; X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(h) + .5) * q) / f); n = np.sqrt(1 + X * X + Y * Y); d = [(F[i] + X * R[i] + Y * U[i]) / n for i in range(3)]; return d, n, sum(d[i] * c[i] for i in range(3))
def ll(c, d, t): P = [c[i] + t * d[i] for i in range(3)]; rr = np.sqrt(P[0] ** 2 + P[1] ** 2 + P[2] ** 2); return P, rr, np.degrees(np.arctan2(P[1], P[0])), np.degrees(np.arcsin(np.clip(P[2] / rr, -1, 1)))
def render(cam, h, T, near, far=None, marks=None, SS=1.25, scale=1., CS=.6, STEPS=44, cities=.62, gain=1., cl=1., day=0., mk=1.):
    """h: hours GMT of 3 October. near/far: lights now. marks: (lat, lon) of every flash so far, left as sparks on the map."""
    c, R, U, F, f, cy = cam; cc = float(c @ c); dist = math.sqrt(cc) - 1; w, hh = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS); d, nr, b = rays(cam, w, hh, q); disc = b * b - (cc - 1); hit = (disc > 0) & (b < 0); per = np.sqrt(np.maximum(cc - b * b, 1e-9)); t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), np.maximum(-b, 0)); P, rr, lon, lat = ll(c, d, t)
    NM = near_maps(h, T); LM = light_maps(near); wf = float(sm(dist, .35, .8)); FM = far_maps(h) if dist > .10 else None; FL = far_light(far if far is not None else ()) if FM is not None else None
    lim = np.where(b < 0, per - 1, dist + b * .6).astype(f32); yy = np.linspace(0, 1, hh, dtype=f32)[:, None, None]; sky = np.ones((hh, w, 1), f32) * (A3(.003, .005, .012) * (1 - yy) + A3(.004, .008, .018) * yy); sc = max(.010 * min(1, dist * 3), .0025); sky = sky + day * (A3(.10, .13, .30) + A3(.75, .42, .26) * np.exp(-np.maximum(lim, 0) / (sc * 6))[..., None]) + np.exp(-np.maximum(lim, 0) / sc)[..., None] * A3(.09, .22, .46) + np.exp(-np.maximum(lim, 0) / (sc * 4.5))[..., None] * A3(.018, .055, .13)
    V, mag = stars(); z = V @ F; k = z > .2; sx, sy = (W / 2 + f * (V[k] @ R) / z[k]) / q, (cy - f * (V[k] @ U) / z[k]) / q; ok = (sx > 2) & (sx < w - 3) & (sy > 2) & (sy < hh - 3); st = np.zeros((hh, w), f32); np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(mag[k][ok], 1.5) * SS * SS * 2.2); sky = sky + (cv2.GaussianBlur(st, (0, 0), .62 * SS) * (lim > sc * 1.5))[..., None] * A3(.95, .92, 1.15); out = sky
    if hit.any():
        cv = np.clip(-sum(d[i] * P[i] for i in range(3)), .03, 1); fp = np.degrees(t * nr / f * q) / np.maximum(cv, .15) ** .6; fm = float(np.median(fp[hit])); dy, wa, lt, e = ground("world", lon, lat, fp)
        for n in ("ven", "mar"):
            if fm > .09: continue
            x0, x1, y0, y1 = BOX[n]; m = sm(np.minimum(np.minimum(lon - x0, x1 - lon), np.minimum(lat - y0, y1 - lat)), 0, .5).astype(f32) * hit
            if m.max() > 0: a_, b_, l_, e_ = ground(n, lon, lat, fp); dy = dy * (1 - m[..., None]) + a_ * m[..., None]; wa, lt, e = wa * (1 - m) + b_ * m, lt * (1 - m) + l_ * m, e * (1 - m) + e_ * m
        px = np.maximum(fp, 1e-5) * 111000; gx, gy = cv2.Sobel(e.astype(f32), cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(e.astype(f32), cv2.CV_32F, 0, 1, scale=.125); ex = np.clip(2.5 + 7 * sm(np.log2(px / 250), 0, 4), 2.5, 10); sh = np.clip(-(gx * .75 + gy * .66) / px * ex, -.95, 1.1)[..., None]; land = 1 - wa[..., None]; lum = dy.mean(-1, keepdims=True); g = np.clip(lum + (dy - lum) * .7, 0, 1) ** .72
        L = at(LM, NEAR, lon, lat); glow = (L[..., 0] * .35 + L[..., 1] * .8 + L[..., 2] * 1.1)[..., None] * gain; glow = glow / (1 + .5 * glow)
        if FL is not None: glow = glow * (1 - wf) + (at(FL, FAR, lon, lat)[..., None] * .25 * wf)
        g = g / (1 + .55 * g); nland = (g * A3(.27, .36, .48) * .42 + A3(.005, .008, .016)) * (1 + .95 * sh); dep = np.clip(-e / 5000, 0, 1)[..., None]; nsea = A3(.007, .024, .046) * (1 - dep) + A3(.004, .010, .024) * dep
        mu = 300; n1 = nz(noise(1024, 1.4, 6), lon * mu + T * 6, lat * mu - T * 3); n2 = nz(noise(1024, 3.4, 7), lon * mu * .4 - T * 3, lat * mu * .4 + T * 2); rip = (n1 * .5 + n2 * .6) * float(1 - sm(math.log2(max(fm, 1e-5) / .002), 0, 4))
        nsea = nsea * (1 + .07 * rip)[..., None]; gnd = nland * land + nsea * (1 - land); gnd = gnd if day <= 0 else gnd * (1 - day) + day * (land * g * A3(1.02, .76, .50) * (1 + .9 * sh) + (1 - land) * A3(.09, .22, .37) * (1 + .10 * rip)[..., None]); gnd = gnd + glow * VIO * (land * (g * .9 + .08) * (1 + .8 * sh) + (1 - land) * (.40 + .09 * np.clip(rip, -1.2, 2.2))[..., None]) * .95
        tw = sm(nz(noise(1024, 1.0, 21), lon * 700, lat * 700), .5, 2.0) * 3.2 + sm(nz(noise(1024, 1.0, 22), lon * 330, lat * 330), .9, 2.2) * 2.0; kz = float(1 - sm(math.log2(max(fm, 1e-5) / .0022), 0, 3)); lt = lt * (1 - kz + kz * (.07 + tw)) * (1 - .92 * day); bl = cv2.GaussianBlur(lt.astype(f32), (0, 0), 3 * SS); gnd = gnd + (lt[..., None] * A3(1.15, .74, .40) + bl[..., None] * A3(.42, .20, .10)) * cities
        am = (1 - np.exp(-.030 / np.maximum(cv, .03)))[..., None]; gnd = gnd * (1 - am * .8) + (A3(.012, .030, .060) * (1 - day) + A3(.42, .32, .34) * day) * am; aa = np.clip((1 - per) * f / nr * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * (b < 0)[..., None]; out = gnd * aa + sky * (1 - aa)
    out = cv2.resize(out.astype(f32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    # the cloud: walk each ray down through the air
    w2, h2 = int(W * scale * CS), int(H * scale * CS); q2 = W / w2; d, nr, b = rays(cam, w2, h2, q2); d = [a for a in d]; R1 = 1 + TOP * 1.12; d1 = b * b - (cc - R1 * R1); on = (d1 > 0) & ((b < 0) | (cc < R1 * R1)); s1 = np.sqrt(np.maximum(d1, 0)); ta = np.maximum(-b - s1, 0); d0 = b * b - (cc - 1); tb = np.where((d0 > 0) & (b < 0), -b - np.sqrt(np.maximum(d0, 0)), -b + s1); col = np.zeros((h2, w2, 3), f32); tr = np.ones((h2, w2), f32); jit = (np.random.default_rng(3).random((h2, w2)) + T * 30 * .618) % 1; span = (tb - ta) * on
    n = (STEPS if dist > .1 else 84) if dist < .6 else 26; near3 = dist < .6; zc = np.full((h2, w2), 9., f32)
    for i in range(n):
        t = ta + span * (i + jit) / n; P, rr, lon, lat = ll(c, d, t); al = ((rr - 1) / (TOP)).astype(f32); w3 = 0
        if dist < .6:
            X3, Y3, Z3 = lon * 109, lat * 111, al * 48; k3 = 1.15; w3 = n3(X3 * k3 + Y3 * .2, Y3 * k3 - X3 * .2, Z3 * k3); w4 = n3(X3 * k3 + 41, Y3 * k3 + 17, Z3 * k3 + 60); fine = n3(X3 * 3.3, Y3 * 3.3 + X3 * .5, Z3 * 3.3 + 9); lk = n3((X3 + 3.) * k3 + (Y3 + 2.) * .2, (Y3 + 2.) * k3 - (X3 + 3.) * .2, (Z3 + 4.) * k3); w3 = w3 * .85 + fine * .30; bump = np.clip(1 + (w3 - lk) * .36, .25, 2.1); m = at(NM, NEAR, lon + w3 * .050, lat + w4 * .050)
        else: m = at(NM, NEAR, lon, lat)
        ew = sm(np.minimum(np.minimum(lon - NEAR[2], NEAR[3] - lon), np.minimum(lat - NEAR[0], NEAR[1] - lat)), 0, 1.2).astype(f32); L = at(LM, NEAR, lon, lat); ht, shd, bh = m[..., 0] * ew, m[..., 1], m[..., 2] * ew
        if FM is not None: m2 = at(FM, FAR, lon, lat); ed = sm(np.minimum(np.minimum(lon - FAR[2], FAR[3] - lon), np.minimum(lat - FAR[0], FAR[1] - lat)), 0, 9).astype(f32); wn = ew * (1 - wf); ht = m[..., 0] * wn + m2[..., 0] * ed * (1 - wn); shd = shd * wn + m2[..., 1] * (1 - wn)
        if dist < .6: hv = ht + w3 * .055 * sm(ht, .1, .5); shd = shd * bump; lid = sm(hv - al, -.012, .07); sheet = lid * sm(al - hv + .17 + .10 * ht, 0, .09); col_ = lid * sm(bh + w3 * .05 - .52 - .10 * sm(al, .0, .35) * (1 - sm(al, .5, .85)), 0, .07) * sm(al + w3 * .02, .05, .11); dn = np.maximum(sheet, col_) * sm(ht, .03, .28) * on
        else: dn = sm(ht - al, -.015, .10) * sm(ht, .03, .28) * on
        ds = (span / n / (TOP)).astype(f32); a = (1 - np.exp(-dn * ds * (6.5 if dist < .6 else 7))) * cl
        up = np.clip(al / np.maximum(ht, .05), 0, 1); amb = (A3(.010, .014, .022) * (1 - day) + A3(.30, .26, .34) * day + (A3(.105, .130, .165) * (1 - day) + A3(1.05, .74, .55) * day) * (np.maximum(shd, 0) ** 1.7 * (.18 + .82 * up ** 1.5))[..., None] * (.30 + .70 * ht)[..., None])
        dp = np.clip(1 - (ht - al) / .55, .25, 1); gl = (L[..., 0] * (.55 + .75 * (1 - np.abs(al - .5 * ht))) + L[..., 1] * .85 + L[..., 2] * .42) * gain; gl = gl / (1 + .55 * gl); inn = gl * dp * (.32 + .62 * shd) * (1 + .22 * np.clip(w3, -1.5, 2)); e_ = inn[..., None] * VIO + (np.maximum(inn - .75, 0) ** 1.25)[..., None] * HOT * .42
        if FL is not None and wf > 0: gg = at(FL, FAR, lon, lat); e_ = e_ * (1 - wf) + (gg[..., None] * VIO * .5 + (np.maximum(gg - .45, 0))[..., None] * HOT * .8) * wf
        col += (tr * a)[..., None] * (amb + e_); zc = np.where((tr > .5) & (tr * (1 - a) <= .5), t, zc).astype(f32); tr = tr * (1 - a)
    up = lambda a: cv2.resize(a, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC); col = cv2.GaussianBlur(col, (0, 0), .95); tr = cv2.GaussianBlur(tr, (0, 0), .95); im = out * np.clip(up(tr), 0, 1)[..., None] + np.maximum(up(col), 0)
    if near3: im = bolts(im, cam, near, zc, scale, gain)
    if marks is not None and len(marks[0]):                                 # every flash so far, a spark that stays
        la, lo, al = marks; v = np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], 1); u = v - c; z = u @ F; sx, sy = (W / 2 + f * (u @ R) / z) * scale, (cy - f * (u @ U) / z) * scale; ok = (z > 0) & (sx > 1) & (sx < im.shape[1] - 2) & (sy > 1) & (sy < im.shape[0] - 2) & (((c - v) * v).sum(1) > 0); s = np.zeros(im.shape[:2], f32); X, Y = sx[ok], sy[ok]; xi, yi = X.astype(int), Y.astype(int); fx, fy = X - xi, Y - yi; A = al[ok]
        for ox, oy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.add.at(s, (yi + oy, xi + ox), ww * A)
        p = cv2.GaussianBlur(s, (0, 0), 1.0 * scale) * 6.3 * scale ** 2; w_ = cv2.GaussianBlur(s, (0, 0), 7 * scale) * 90 * scale ** 2; im = im + mk * ((1 - np.exp(-p * 1.5))[..., None] * A3(.95, .72, 1.25) * .75 + (1 - np.exp(-w_ * .10))[..., None] * A3(.42, .16, .72) * .55)
    br = np.maximum(im - .62, 0); im = im + cv2.GaussianBlur(br, (0, 0), 8 * scale) * .5 + cv2.GaussianBlur(br, (0, 0), 38 * scale) * .42; im = 1 - np.exp(-im * 1.85); im = np.clip(im, 0, 1) ** (1 / 1.7); im = im * (1 - .30 * (1 - im) ** 2 * (1 - day)); im = im + np.random.default_rng(int(T * 30) + 1).normal(0, .007, im.shape[:2])[..., None].astype(f32); return np.clip(im * 255, 0, 255).astype(np.uint8)
def look(la, lo, head, tilt, dist, fov=36, cy=1000):
    e, n, u = enu(la, lo); fw = e * math.sin(r(head)) + n * math.cos(r(head)); c = u + dist * (math.cos(r(tilt)) * u - math.sin(r(tilt)) * fw); F = u - c; F /= np.linalg.norm(F); R = np.cross(F, fw * math.cos(r(tilt)) + u * math.sin(r(tilt))); R /= np.linalg.norm(R); return c, R, np.cross(R, F), F, W / 2 / math.tan(r(fov / 2)), cy
