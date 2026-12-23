"""The solstice Reels' globe (satellite land by day, city lights by night, coral sunset line, stars), for a whole turn of the world, with time zones that light up gold as midnight reaches them.
prep7.py makes data/world7.npz from solstice-sunset-sa/data. earth(t, lon0, lat0, R, hours, zones=f) -> image, xy(lon, lat)"""
import math, os, datetime as dt, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
import film as N
W, H, SS = 1080, 1920, 1.25; BG, PAPER, STONE, GOLD, CORAL = (20, 17, 32), (245, 241, 234), (200, 194, 204), (243, 199, 128), (232, 128, 122)
A = lambda *v: np.array(v, np.float32); S01 = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
def world(): z = np.load(os.path.join(N.HERE, "data/world7.npz")); return {k: z[k] for k in z.files}
def noises():
    r = np.random.default_rng(2112)
    def n(sy, sx, lo=4.): q = r.standard_normal((1024, 1024)).astype(np.float32); a = gaussian_filter(q, (sy, sx), mode="wrap") - .85 * gaussian_filter(q, (sy * lo, sx * lo), mode="wrap"); return (a / a.std()).astype(np.float32)
    return n(19, 6, 3.6), n(5, 1.5, 4.2), n(2.3, .7)
def sky(w, h):
    s = np.zeros((h, w, 3), np.float32) + A(*BG); r = np.random.default_rng(11); n = 700
    for x, y, b in zip(r.integers(0, w, n), r.integers(0, h, n), r.random(n) ** 3 * 150): s[y, x] += b
    return cv2.GaussianBlur(s, (3, 3), .7)
def earth(t, lon0, lat0, R, hours, CY=1000, zones=None):
    w, h = int(W * SS), int(H * SS); r = math.radians; lon0 = (lon0 + 180) % 360 - 180; p = r(lat0); D = N.cached("world7", world)
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5 - w / 2) / (R * SS), (CY * SS - np.arange(h, dtype=np.float32) - .5) / (R * SS)); rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k; Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1))).astype(np.float32); lon = ((lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180).astype(np.float32)
    hw, ww = D["land"].shape; mx, my = ((lon + 180) / 360 * ww - .5).astype(np.float32), ((90 - lat) / 180 * hw - .5).astype(np.float32); q = lambda a: cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    day, land, coast, li, gl = q(D["day"]), q(D["land"])[..., None] / 255, q(D["coast"])[..., None] / 255, q(D["lights"])[..., None] / 255, q(D["glow"])[..., None] / 255
    sla, slo = N.sun(dt.datetime(2026, 12, 31) + dt.timedelta(hours=hours)); la = np.radians(lat); alt = np.degrees(np.arcsin(np.clip(np.sin(la) * math.sin(r(sla)) + np.cos(la) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(np.float32); a2 = alt; alt = alt[..., None]
    s_, m_, f_ = N.cached("noise7", noises); nx, ny = (((lon - lon0 + 540) % 360 - 180) * np.cos(la) * 15 * R / 1100).astype(np.float32), (-lat * 15 * R / 1100).astype(np.float32); T = lambda n, a, b: cv2.remap(n, np.mod(nx + a + 512, 1024).astype(np.float32), np.mod(ny + b + 512, 1024).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    hg = T(s_, -t * 2.2, t * 1.5) * .62 + T(m_, -t * 6, -t * 3.2) * .42 + T(f_, t * 4.2, -t * 5) * .22; gy, gx = np.gradient(hg); a, b = -gx * .55, -gy * .55; inv = 1 / np.sqrt(a * a + b * b + 1); a, b, c = a * inv, b * inv, inv
    sd = S01(a2, -.65, 1.95); tw = np.exp(-((a2 + .3) / 1.8) ** 2); d1, d2 = np.clip(a * -.25 + b * .31 + c * .918, 0, 1), np.clip(a * .26 - b * .22 + c * .94, 0, 1); vis = np.clip(Z * 3 - .6, 0, 1)
    xp = [-8, -3.6, -1.6, -.7, .05, .85, 2, 4, 7]; sea = np.stack([np.interp(a2, xp, v).astype(np.float32) for v in ([26, 32, 42, 104, 160, 104, 76, 80, 86], [25, 30, 36, 68, 92, 88, 90, 100, 108], [52, 58, 66, 84, 98, 124, 148, 162, 172])], -1)
    sea += .8 * (((d2 ** 9) * (.28 + .72 * sd))[..., None] * A(20, 28, 52) + ((d1 ** 14) * (.14 + .5 * sd + .35 * tw))[..., None] * A(60, 40, 46) + ((d1 ** 46) * (.08 + .4 * sd + .75 * tw))[..., None] * A(150, 94, 84) + ((d1 ** 135) * (.05 + .25 * sd + .95 * tw))[..., None] * A(226, 184, 156)) * vis[..., None]
    sea += ((d1 ** 320 * .85 + d2 ** 160 * .3) * sd * .9 * vis)[..., None] * A(255, 246, 228); band = np.exp(-((alt + .15) / 1.5) ** 2); sea += band * A(66, 26, 22)
    df = S01(alt, -.85, 2.55); ld = (day * .30 + A(24, 22, 44)) * (1 - df) + day * (.84 + .26 * df) * df + np.exp(-((alt + .35) / 1.7) ** 2) * A(76, 34, 24); on = S01(-alt, -.05, 1.7); amber = gl * A(230, 146, 76) * 1.4 + li * A(255, 232, 190) * 1.7; ld += on * .62 * amber
    rgb = sea * (1 - land) + ld * land; nk = np.clip((-alt - .35) / 1.8, 0, 1); ck = coast * .55; rgb = rgb * (1 - ck) + (A(128, 130, 160) * nk + A(190, 178, 160) * (1 - nk)) * ck
    if zones is not None:
        ids, mid = N.cached("zones", lambda: (lambda z: (z["ids"], z["mid"]))(np.load(os.path.join(N.HERE, "zones", "zones.npz")))); hz, wz = ids.shape; o, fl, _ = zones(mid)
        zi = cv2.remap(ids, np.mod((lon + 180) / 360 * wz, wz - 1).astype(np.float32), np.clip((90 - lat) / 180 * hz, 0, hz - 1).astype(np.float32), cv2.INTER_NEAREST); so, sf = (cv2.GaussianBlur(np.asarray(v, np.float32)[zi], (0, 0), 1.2 * SS)[..., None] for v in (o, fl))
        dn = 1 - .55 * df; lum = (day @ A(.3, .59, .11))[..., None] / 255                                      # lit land: burnished gold with its own terrain; lit sea: deep copper
        gland = np.minimum(A(236, 168, 84) * (.52 + 1.05 * lum), 255) + amber * .75 * on; gsea = A(148, 74, 76) * (.86 + (sea @ A(.3, .59, .11))[..., None] / 150) ; tgt = gland * land + gsea * (1 - land); k = np.clip(so * dn * (.86 * land + .74 * (1 - land)), 0, 1); rgb = rgb * (1 - k) + tgt * k
        rgb += sf * dn * (A(255, 214, 150) * .55 * land + A(255, 170, 130) * .34 * (1 - land)); e3 = np.ones((3, 3), np.uint8); ln = cv2.GaussianBlur((cv2.dilate(zi, e3) != cv2.erode(zi, e3)).astype(np.float32), (0, 0), .8 * SS)[..., None] * S01(Z, .1, .4)[..., None]; ln = np.clip(ln * (.26 + 1.8 * sf), 0, .9); rgb = rgb * (1 - ln) + A(255, 226, 178) * ln
    rgb *= (.72 + .28 * np.sqrt(Z))[..., None]; lit = np.clip((alt + 4) / 8, 0, 1); air = lit * A(96, 132, 214) + (1 - lit) * A(92, 78, 150); px = ((rho - 1) * R)[..., None]
    ri = np.exp(-(np.clip(-px, 0, None) / (.012 * R + 6)) ** 1.5) * .2; rgb = rgb * (1 - ri) + air * ri; disc = np.clip(.5 - px * SS, 0, 1); out = rgb * disc + (N.cached("sky7", lambda: sky(w, h)) + air * np.exp(-(np.clip(px, 0, None) / (.018 * R + 8)) ** 1.2) * .85) * (1 - disc)
    im = cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) + N.cached("gr7", lambda: (np.random.default_rng(7).standard_normal((H, W)).astype(np.float32) * 1.3)[..., None])
    def xy(lo, la_): a, b = r(la_), r(lo - lon0); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b); return W / 2 + R * math.cos(a) * math.sin(b), CY - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), xy
