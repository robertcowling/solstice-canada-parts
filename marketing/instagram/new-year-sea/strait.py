"""The Singapore Strait from above at night, close up: ESA WorldCover's 10 m coast and built-up land, NASA Black Marble light, AWS terrain. strait(t, lon, lat, width_deg, lit2, edge2) -> image, xy. lit2: how far Singapore and Johor are into their midnight; Batam and Riau stay dark."""
import os, numpy as np, cv2
from PIL import Image
import globe_sea as E
H_ = E.H_; W, H, SS = E.W, E.H, E.SS; A = E.A; f = np.float32
def data():
    c = np.asarray(Image.open(H_ + "/data/sg_cover.png")); h, w = c.shape; land = ((c != 0) & (c != 80)).astype(f); built = cv2.GaussianBlur((c == 50).astype(f), (0, 0), 1.1); tree = cv2.GaussianBlur((c == 10).astype(f), (0, 0), 1.2)
    n = np.asarray(Image.open(H_ + "/data/strait_black.png").convert("RGB"), f) / 255; k = np.clip(n[..., 0] * .6 + n[..., 1] * .4 - .16, 0, 1) / .84; k = cv2.resize(cv2.GaussianBlur(k, (0, 0), 1.5), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    z = np.load(H_ + "/data/sg_z9.npz"); e = z["e"].astype(f) / 2; Z, x0, y0 = z["o"]; N = 256 * 2 ** int(Z); lon = 103 + (np.arange(w) + .5) / w * 2; lat = 2.3 - (np.arange(h) + .5) / h * 2.2
    mx = (lon + 180) / 360 * N - x0 * 256 - .5; my = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * N - y0 * 256 - .5; q = cv2.remap(e, np.tile(mx.astype(f), (h, 1)), np.tile(my.astype(f)[:, None], (1, w)), cv2.INTER_CUBIC); q = cv2.GaussianBlur(np.sqrt(np.maximum(q, 0)), (0, 0), 3); gy, gx = np.gradient(q)
    zn = cv2.resize(np.asarray(Image.open(H_ + "/data/sg_zone.png")), (w, h), interpolation=cv2.INTER_NEAREST); coast = cv2.GaussianBlur(cv2.morphologyEx(land, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), (0, 0), .9); yy, xx = np.mgrid[0:h, 0:w]; dist = np.hypot(103 + xx / w * 2 - 103.85, 2.3 - yy / h * 2.2 - 1.29).astype(f)
    return dict(land=cv2.GaussianBlur(land, (0, 0), .7), built=built, tree=tree, li=k.astype(f), sh=np.clip((gx + gy) * 1.6, -1, 1).astype(f), z2=cv2.GaussianBlur((zn == 2).astype(f), (0, 0), 1), coast=coast, dist=dist)
def strait(t, lon0, lat0, wd, lit, CY=1000):
    D = E.cached("strait", data); hh, wh = D["land"].shape; w, h = int(W * SS), int(H * SS); pp = wd / w; X, Y = np.meshgrid((np.arange(w, dtype=f) + .5 - w / 2) * pp, (CY * SS - np.arange(h, dtype=f) - .5) * pp); lon, lat = lon0 + X, lat0 + Y
    mx, my = ((lon - 103) / 2 * wh - .5).astype(f), ((2.3 - lat) / 2.2 * hh - .5).astype(f); q = lambda n: cv2.remap(D[n], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    land, built, tree, li, sh, z2, coast, dist = (q(n) for n in ("land", "built", "tree", "li", "sh", "z2", "coast", "dist")); s_, m_, f_ = E.cached("noise", E.noises); nx, ny = (X / wd * 620).astype(f), (-Y / wd * 620).astype(f); T = lambda n, a, b, c=1.: cv2.remap(n, np.mod(nx * c + a + 512, 1024).astype(f), np.mod(ny * c + b + 512, 1024).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    hg = T(s_, -t * 3, t * 2) * .6 + T(m_, -t * 7, -t * 4) * .42 + T(f_, t * 5, -t * 6) * .2; gy, gx = np.gradient(hg); a, b = -gx * .6, -gy * .6; c = 1 / np.sqrt(a * a + b * b + 1); d1 = np.clip(a * c * .26 - b * c * .22 + c * .94, 0, 1); J, B = A(*E.BAND[2]), A(*E.BAND[3])
    o = np.zeros((h, w), f); ed = np.zeros((h, w), f)
    for t0, sp, amp in lit:
        u = np.clip((t0 - dist / sp) / .55, 0, 1); o = np.maximum(o, u * u * (3 - 2 * u) * amp); v = t0 - dist / sp; ed = np.maximum(ed, np.where(v > 0, np.exp(-np.maximum(v, 0) / .45), 0) * np.clip(v / .12, 0, 1))
    on = o * z2; ed = ed * z2; town = np.clip(built * (.10 + .95 * li ** 1.4) + li ** 1.6 * .16, 0, 1.1)
    dark = A(50, 46, 84) * (1 + .5 * sh)[..., None] + A(10, 14, 18) * tree[..., None]; dark = dark * (1 - .6 * np.minimum(town, 1))[..., None] + town[..., None] * A(232, 158, 84) * .66
    glow = J * (.36 + .10 * tree + .20 * sh)[..., None] + town[..., None] * (J * .34 + A(134, 118, 84)); ld = dark * (1 - on[..., None]) + glow * on[..., None] + ed[..., None] * (J * .4 + 45)
    sea = np.ones((h, w, 1), f) * A(20, 24, 52) + (d1 ** 14)[..., None] * A(14, 18, 34) + (d1 ** 60)[..., None] * A(44, 54, 84)
    g = 6; src = (land * (town * .8 + .2))[..., None] * (J * on[..., None] * 1.15 + A(214, 150, 92) * (.62 * (1 - on))[..., None]); sm = cv2.resize(src, (w // g, h // g), interpolation=cv2.INTER_AREA); g1, g2 = (cv2.resize(cv2.GaussianBlur(sm, (0, 0), s), (w, h)) for s in (6, 22)); sea = sea + g1 * .30 + g2 * .42 + (g1 + g2) * ((d1 ** 46) * .8 + (d1 ** 120) * .9)[..., None]
    L = land[..., None]; rgb = sea * (1 - L) + ld * L + (coast * .34)[..., None] * (A(150, 146, 196) * (1 - on[..., None]) + (J * .8 + 40) * on[..., None]); rgb += (g1 * .12) * L
    v = 1 - .30 * np.clip(np.hypot(np.linspace(-1, 1, w, dtype=f)[None], np.linspace(-1, 1, h, dtype=f)[:, None]) - .55, 0, 1); rgb *= v[..., None]; kn = 205.; ov = np.maximum(rgb - kn, 0); rgb = np.where(rgb > kn, kn + (255 - kn) * (1 - np.exp(-ov / (255 - kn) * .8)), rgb)
    im = cv2.resize(rgb.astype(f), (W, H), interpolation=cv2.INTER_AREA) + E.cached("gr", lambda: (np.random.default_rng(7).standard_normal((H, W)).astype(f) * 1.3)[..., None])
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), lambda lo, la: (W / 2 + (lo - lon0) / wd * W, CY - (la - lat0) / wd * W, 1.)
