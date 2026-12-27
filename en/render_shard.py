"""render_elnino_v5.py: TRUE california-twin / london-calgary crispness edition!
"Right now, this sea is up to 6°C too warm." (NOAA OISST v2.1 Dec 2026 vs Dec 2021)

Key technical fixes over v4:
1. SS = 1.5 (1620x2880 -> INTER_AREA down to 1080x1920) on EVERY frame — exact california-twin & london-calgary crispness!
2. Clean NOAA OISST v2.1 mask (fixes the -9.99 land sentinel bug that bled muddy dark halos along coastlines!)
3. Exact latitude-twin / latitude-51 velvety sea colourway (indigo -> cornflower -> plum-rose -> burnished copper -> champagne-gold)
   with living multi-scale micro-ripples, broad lavender sheen, sea-shelf coast glow & Lambert shading — NO muddy beige slab, NO white contours!
4. Natural Earth 50m vector coastlines drawn at 16x subpixel AA (razor-thin champagne-gold thread + subtle bloom)
   + latitude-twin's exact graded 4K world & high-res Americas ring (24 px/deg Andes relief & golden city lights)!
5. Monumental edge-to-edge framing (london-calgary cover + FULL-BLEED 9:16 split-screen Dec 2021 | Dec 2026!) — NO small balls in void!
6. Zero eyebrows, zero tiny credit lines cutting across Peru, whisper-fine silk wind filaments, NO "send this to someone" CTA!
"""
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

Image.MAX_IMAGE_PIXELS = None

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(HERE, "fonts/Gloock-Regular.ttf")):
    RUNNER_MODE = True
    D5 = os.path.join(HERE, "data_v5")
    FACTS_PATH = os.path.join(HERE, "data/facts.json")
    FONTS_DIR = os.path.join(HERE, "fonts")
    GLOOCK = os.path.join(FONTS_DIR, "Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(HERE, "wordmark.png")
    PRINT_CLOSE_PATH = None
else:
    RUNNER_MODE = False
    ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
    D5 = os.path.join(HERE, "data_v5")
    FACTS_PATH = os.path.join(HERE, "data/facts.json")
    FONTS_DIR = os.path.join(ROOT, "studio/jobs/history/fonts/static")
    GLOOCK = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
    PRINT_CLOSE_PATH = os.path.join(ROOT, "products/shop/skies-paper-framed.jpg")

W, H, FPS = 1080, 1920, 30
GLOBE_DUR = 44.50
XF_START = 43.55
TOTAL_DUR = 51.50
N_GLOBE = int(round(GLOBE_DUR * FPS))
f32 = np.float32
A = lambda *v: np.array(v, f32)

# Exact Warm Sector dusk palette (straight from latitude-twin & latitude-51)
BG_INK = (17, 13, 32)
PAPER = (255, 250, 242)
STONE = (224, 218, 232)
COLD = (176, 208, 255)
GOLD = (255, 214, 140)
WARM = (255, 178, 120)
COAST_CORE = (255, 236, 188)
COAST_GLOW = (255, 168, 78)

# Silky dip-to-plum chapter cuts
CHAPTER_DIPS = [
    (4.30, 0.26),    # Act 1 (Monumental Hook) -> Act 2 (Full-bleed Split Dec 2021 | Dec 2026)
    (11.60, 0.26),   # Act 2 (Split)           -> Act 3 (Live Slosh Morph)
    (17.30, 0.26),   # Act 3 (Morph)           -> Act 4 (Peru / Ecuador / Galapagos macro)
    (25.80, 0.26),   # Act 4 (Peru)            -> Act 5 (Pacific Horizon Ripples)
    (36.20, 0.24),   # Act 5 (Ripples)         -> Act 6 (Historic 4-Bar Peak)
]

CAPTIONS = [
    (4.55, 11.35, "Trade winds stall — warmth floods east."),
    (11.95, 16.95, "8,000 miles across the Pacific."),
    (17.65, 21.85, "Arriving off Peru right at Christmas."),
    (22.05, 25.45, "Named El Niño — the Christ Child."),
    (26.15, 31.00, "It shifts rain and storm tracks globally."),
    (31.20, 35.85, "Wetter Americas. Drier Asia & Australia."),
    (36.50, 40.00, "Highest weekly peak since 1981."),
    (40.20, 43.25, "One ocean — felt around the world."),
]


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ease_out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def S(x, a, b):
    x = np.clip((x - a) / (b - a), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def sea_colour_v5(anom):
    """Exact latitude-twin / latitude-51 porcelain-velvet sea ramp tuned for ENSO anomalies:
       deep midnight indigo -> cornflower sapphire -> dusty plum-indigo (neutral) ->
       twilight mauve-rose -> muted terracotta -> burnished copper -> glowing amber-peach -> champagne gold!"""
    xs = [-4.2, -2.4, -1.2, -0.2, 0.4, 1.3, 2.5, 3.8, 5.2, 6.6]
    pts = [
        (13, 22, 62),    # -4.2°C deep La Nina indigo
        (22, 42, 102),   # -2.4°C velvety sapphire
        (36, 58, 126),   # -1.2°C cornflower blue (Dec 2021)
        (46, 52, 106),   # -0.2°C signature dusk slate-indigo
        (68, 56, 108),   # +0.4°C twilight violet
        (106, 68, 106),  # +1.3°C dusty plum-rose
        (146, 82, 98),   # +2.5°C muted rose-terracotta
        (186, 106, 86),  # +3.8°C burnished copper (Nino-3.4 peak!)
        (218, 140, 92),  # +5.2°C glowing sunset amber-peach
        (242, 182, 124), # +6.6°C luminous champagne-gold (Peru peak!)
    ]
    a = np.clip(anom, -4.5, 7.0)
    return np.stack([np.interp(a, xs, [p[i] for p in pts]) for i in range(3)], axis=-1).astype(f32)


def ll_to_vec(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)


class Cam:
    def __init__(self, lat, lon, dist, fov, cy, tilt=0.0):
        u = ll_to_vec(lat, lon)
        e = np.cross([0.0, 0.0, 1.0], u)
        e /= np.linalg.norm(e)
        n = np.cross(u, e)
        tr = math.radians(tilt)
        self.F = -u * math.cos(tr) + n * math.sin(tr)
        self.R = e
        self.U = np.cross(self.R, self.F)
        self.c = u - self.F * dist
        self.f = (W / 2.0) / math.tan(math.radians(fov / 2.0))
        self.cy = cy

    def project(self, la, lo, up=0.0):
        p = ll_to_vec(la, lo) * (1.0 + up)
        q = p - self.c
        z = float(q @ self.F)
        if z <= 1e-4:
            return -9999.0, -9999.0, False
        return W / 2.0 + self.f * float(q @ self.R) / z, self.cy - self.f * float(q @ self.U) / z, bool((self.c - p) @ p > 0.015)

    def project_vecs(self, vecs):
        q = vecs - self.c[None, :]
        z = q @ self.F
        vis = (z > 0.0) & (((self.c[None, :] - vecs) * vecs).sum(axis=1) > 0.018)
        zs = np.where(z > 1e-4, z, 1.0)
        return W / 2.0 + self.f * (q @ self.R) / zs, self.cy - self.f * (q @ self.U) / zs, vis


def font(path, size, _c={}):
    k = (path, int(round(size)))
    if k not in _c:
        _c[k] = ImageFont.truetype(path, k[1])
    return _c[k]


def text_halo(im, xy, s, size, col=PAPER, a=1.0, anchor="mm", face=INTER_B, sh=0.92):
    """Exact california-twin double-blurred navy halo text on float RGB (0..255)."""
    if a <= 0.01:
        return
    ft = font(face, size)
    w = int(ft.getlength(s)) + 120
    h = int(size * 1.65) + 90
    x, y = xy
    ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]
    m_im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m_im).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2
    ix, iy = math.floor(fx), math.floor(fy)
    m = cv2.warpAffine(np.asarray(m_im), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f32) / 255.0
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13.0) * 1.5, 0.0, 1.0) * sh
    x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
    r = im[y0:y1, x0:x1]
    k = s1[q][..., None] * a
    r *= (1.0 - k)
    r += k * A(8, 18, 44) * 0.80
    mk = m[q][..., None] * a
    r *= (1.0 - mk)
    r += mk * A(*col)


def dot_glow(im, x, y, r, col, a):
    if a <= 0.01 or not (-r * 7 < x < W + r * 7 and -r * 7 < y < H + r * 7):
        return
    y0, y1 = max(0, int(y - r * 7)), min(H, int(y + r * 7))
    x0, x1 = max(0, int(x - r * 7)), min(W, int(x + r * 7))
    Y, X = np.ogrid[y0:y1, x0:x1]
    d = np.hypot(X + 0.5 - x, Y + 0.5 - y)
    s = im[y0:y1, x0:x1]
    if s.size == 0:
        return
    s *= (1.0 - (np.exp(-(d / (r * 2.1)) ** 2) * 0.45 * a)[..., None])
    s += (np.exp(-(d / (r * 2.4)) ** 2) * 0.48 * a)[..., None] * A(*col)
    k = (np.clip(r - d + 0.5, 0.0, 1.0) * a)[..., None]
    s *= (1.0 - k)
    s += k * A(*col)
    k2 = (np.clip(r * 0.45 - d + 0.5, 0.0, 1.0) * a)[..., None]
    s *= (1.0 - k2)
    s += k2 * 255.0


def scrim(im, y, s, k):
    im *= 1.0 - (np.exp(-((np.arange(H, dtype=f32) - y) / s) ** 2) * k)[:, None, None]


def strokes_2x(im, segs_list, blur=4.0, gain=1.0):
    """Exact california-twin 2x-supersampled glowing light strokes."""
    if not segs_list:
        return
    lay = np.zeros((H * 2, W * 2, 3), np.uint8)
    for pts, alphas, width, col in segs_list:
        for (x0, y0), (x1, y1), al in zip(pts, pts[1:], alphas):
            if al > 0.015 and -300 < x0 < W + 300 and -300 < x1 < W + 300 and -300 < y0 < H + 300:
                c_al = min(al, 1.0)
                bgr = (int(col[0] * c_al), int(col[1] * c_al), int(col[2] * c_al))
                cv2.line(lay, (int(x0 * 32), int(y0 * 32)), (int(x1 * 32), int(y1 * 32)),
                         bgr, max(1, int(round(width * 2.0))), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, H), interpolation=cv2.INTER_AREA).astype(f32) * gain
    g = l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.65 if blur > 0 else 0.0)
    im[:] = im + g * np.clip(1.0 - im / 300.0, 0.16, 1.0)


def make_great_arc(lat0, lon0, lat1, lon1, bend_lat=0.0, n=120):
    dlo = ((lon1 - lon0 + 180.0) % 360.0) - 180.0
    us = np.linspace(0.0, 1.0, n)
    lats = lat0 + (lat1 - lat0) * us + bend_lat * np.sin(np.pi * us)
    lons = lon0 + dlo * us
    la_r, lo_r = np.radians(lats), np.radians(lons)
    return np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1)


class ElNinoWorldV5:
    def __init__(self):
        self.facts = json.load(open(FACTS_PATH, encoding="utf-8"))

        # Exact latitude-twin graded 4K dusk world
        self.w_day = np.asarray(Image.open(os.path.join(D5, "world_day.jpg")).convert("RGB"), dtype=np.uint8)
        self.w_lit = np.asarray(Image.open(os.path.join(D5, "world_lit.jpg")).convert("L"), dtype=np.uint8)
        self.w_land = np.asarray(Image.open(os.path.join(D5, "world_land.png")).convert("L"), dtype=np.uint8)
        self.w_shelf = np.asarray(Image.open(os.path.join(D5, "world_shelf.png")).convert("L"), dtype=np.uint8)

        # Exact latitude-twin high-res Americas ring (24 px/deg Andes relief + city lights!)
        self.r_box = tuple(int(v) for v in np.load(os.path.join(D5, "ring_box.npy")))
        self.r_day = np.asarray(Image.open(os.path.join(D5, "ring_day.jpg")).convert("RGB"), dtype=np.uint8)
        self.r_sh = np.asarray(Image.open(os.path.join(D5, "ring_sh.jpg")).convert("L"), dtype=np.uint8)
        self.r_land = np.asarray(Image.open(os.path.join(D5, "ring_land.png")).convert("L"), dtype=np.uint8)
        self.r_coast = np.asarray(Image.open(os.path.join(D5, "ring_coast.png")).convert("L"), dtype=np.uint8)
        self.r_lit = np.asarray(Image.open(os.path.join(D5, "ring_lit.jpg")).convert("L"), dtype=np.uint8)

        # Clean EDT-inpainted NOAA OISST v2.1 anomalies (ZERO -9.99 land bleed!)
        ed = np.load(os.path.join(D5, "enso_clean.npz"))
        def embed_global(arr):
            a = arr.astype(f32)[::-1, :]  # lat -60..60 -> top-down 60..-60
            full = np.zeros((1024, 2048), dtype=f32)
            y0 = int(round((90.0 - 60.0) / 180.0 * 1024))
            y1 = int(round((90.0 - (-60.0)) / 180.0 * 1024))
            full[y0:y1, :] = cv2.resize(a, (2048, y1 - y0), interpolation=cv2.INTER_CUBIC)
            return full
        self.anom_now = embed_global(ed["anom_now"])
        self.anom_cool = embed_global(ed["anom_cool"])

        # Precompute 3D unit vectors for ALL Natural Earth 50m coastline segments (super fast projection!)
        raw_c = np.load(os.path.join(D5, "ne_coast.npz"))["line"].astype(float)
        splits = np.flatnonzero(np.isnan(raw_c[:, 0]))
        self.coast_vecs = []
        for seg in np.split(raw_c, splits):
            seg = seg[~np.isnan(seg[:, 0])]
            if len(seg) < 4:
                continue
            la_r, lo_r = np.radians(seg[:, 0]), np.radians(seg[:, 1])
            self.coast_vecs.append(np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1).astype(np.float32))

        # Exact latitude-twin seamless multi-scale ocean ripple noises (1024x1024!)
        r = np.random.default_rng(51)
        def mk_n(s, lo=4.0):
            q = r.standard_normal((1024, 1024)).astype(f32)
            pd = lambda a, k: cv2.GaussianBlur(np.pad(a, 128, mode="wrap"), (0, 0), k)[128:-128, 128:-128]
            a = pd(q, s) - 0.85 * pd(q, s * lo)
            return a / (a.std() + 1e-6)
        self.n1, self.n2, self.n3 = mk_n(9.0), mk_n(3.0), mk_n(1.1)

        # Stars (exact latitude-twin density & crispness)
        g = np.random.default_rng(3)
        sv = g.normal(size=(4200, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.random(4200) ** 5

        # Delicate whisper-fine wind filaments
        rng = np.random.default_rng(14)
        self.gusts = rng.random((150, 6))

        # Teleconnection arcs
        self.rain_arcs = [
            make_great_arc(2.0, -135.0, -7.5, -79.0, bend_lat=-4.0),
            make_great_arc(4.0, -148.0, 29.0, -98.0, bend_lat=+11.0),
            make_great_arc(5.0, -158.0, 34.5, -120.0, bend_lat=+9.0),
        ]
        self.dry_arcs = [
            make_great_arc(-1.0, 168.0, -4.0, 118.0, bend_lat=+3.0),
            make_great_arc(-3.0, 174.0, -25.0, 147.0, bend_lat=-5.5),
        ]

        # Equator & Nino-1+2 box vectors
        lons = np.linspace(-180.0, 180.0, 720)
        lo_r = np.radians(lons)
        self.eq_vecs = np.stack([np.cos(lo_r), np.sin(lo_r), np.zeros_like(lo_r)], axis=-1)
        box_ll = [(0.0, -90.0), (0.0, -80.0), (-10.0, -80.0), (-10.0, -90.0), (0.0, -90.0)]
        bpts = []
        for i in range(len(box_ll) - 1):
            for u in np.linspace(0, 1, 20, endpoint=False):
                bpts.append(ll_to_vec(box_ll[i][0] + (box_ll[i + 1][0] - box_ll[i][0]) * u,
                                      box_ll[i][1] + (box_ll[i + 1][1] - box_ll[i][1]) * u))
        bpts.append(ll_to_vec(*box_ll[0]))
        self.nino12_box = np.array(bpts)

        wm = Image.open(WORDMARK).convert("RGBA")
        self.wm_lg = wm.resize((220, int(round(wm.height * 220 / wm.width))), Image.LANCZOS)
        self.print_close_src = Image.open(PRINT_CLOSE_PATH).convert("RGB") if PRINT_CLOSE_PATH else None

    def render_earth(self, t, cam, morph_u=1.0, sst_op=1.0, ss=None, sun_vec=(0.30, -0.25, 0.85)):
        """EXACT latitude-twin / latitude-51 SS=1.5 globe engine with clean ENSO sea + 16x-AA vector coasts!"""
        ss = ss or float(os.environ.get("SS", 1.5))
        w, h = int(W * ss), int(H * ss)
        X, Y = np.meshgrid((np.arange(w) + 0.5 - w / 2.0) / ss / cam.f,
                           (cam.cy - (np.arange(h) + 0.5) / ss) / cam.f)
        d = cam.F[None, None] + X[..., None] * cam.R + Y[..., None] * cam.U
        nr = np.sqrt((d * d).sum(-1))
        d /= nr[..., None]
        b = d @ cam.c
        cc = float(cam.c @ cam.c)
        disc = b * b - (cc - 1.0)
        hit = (disc > 0.0) & (b < 0.0)
        p = cam.c + (-b - np.sqrt(np.maximum(disc, 0.0)))[..., None] * d
        la = np.degrees(np.arcsin(np.clip(p[..., 2], -1.0, 1.0))).astype(f32)
        lo = np.degrees(np.arctan2(p[..., 1], p[..., 0])).astype(f32)

        per = np.sqrt(np.maximum(cc - b * b, 1e-9))
        limb = np.where(b < 0.0, per - 1.0, 0.5).astype(f32)
        yy = np.linspace(0.0, 1.0, h, dtype=f32)[:, None, None]

        # Exact Warm Sector plum-indigo twilight sky + periwinkle corona
        sky = A(17, 13, 32) * (1.0 - yy) + A(30, 23, 50) * yy
        v, m = self.stars_v, self.stars_m
        z = v @ cam.F
        k = z > 0.2
        sx_ = (W / 2.0 + cam.f * (v[k] @ cam.R) / z[k]) * ss
        sy_ = (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss
        ok = (sx_ > 1) & (sx_ < w - 2) & (sy_ > 1) & (sy_ < h - 2)
        st = np.zeros((h, w), f32)
        st[sy_[ok].astype(int), sx_[ok].astype(int)] = m[k][ok] * 800.0 + 40.0
        sky = sky + cv2.GaussianBlur(st, (0, 0), 0.75 * ss)[..., None] * A(0.95, 0.92, 1.0)
        sky = (sky
               + np.exp(-np.maximum(limb, 0.0) / 0.011)[..., None] * A(128, 146, 244) * 0.95
               + np.exp(-np.maximum(limb, 0.0) / 0.060)[..., None] * A(74, 62, 138) * 0.85)

        # Sample global 4K graded dusk world
        wx = ((lo + 180.0) / 360.0 * 4096.0 - 0.5).astype(f32)
        wy = ((90.0 - la) / 180.0 * 2048.0 - 0.5).astype(f32)
        day = cv2.remap(self.w_day, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f32)
        lnd = cv2.remap(self.w_land, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None].astype(f32) / 255.0
        lit = cv2.remap(self.w_lit, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None].astype(f32) / 255.0
        cst = cv2.remap(self.w_shelf, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None].astype(f32) / 255.0
        sh = np.zeros((h, w, 1), dtype=f32)

        # Seamlessly blend in exact california-twin high-res Americas ring (24 px/deg Andes relief & lights!)
        rx0, rx1, ry0, ry1, rq = self.r_box
        ins = (S(la, ry0 + 0.4, ry0 + 3.0) * S(-la, -ry1 + 0.4, -ry1 + 3.0)
               * S(lo, rx0 + 0.4, rx0 + 3.0) * S(-lo, -rx1 + 0.4, -rx1 + 3.0)).astype(f32)[..., None]
        if ins.max() > 0.01:
            rx = ((lo - rx0) * rq - 0.5).astype(f32)
            ry = ((ry1 - la) * rq - 0.5).astype(f32)
            rday = cv2.remap(self.r_day, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f32)
            rlnd = cv2.remap(self.r_land, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None].astype(f32) / 255.0
            rlit = cv2.remap(self.r_lit, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None].astype(f32) / 255.0
            rcst = cv2.remap(self.r_coast, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None].astype(f32) / 255.0
            rsh = (cv2.remap(self.r_sh, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None].astype(f32) / 255.0 - 0.5)
            day = rday * ins + day * (1.0 - ins)
            lnd = rlnd * ins + lnd * (1.0 - ins)
            lit = rlit * ins + lit * (1.0 - ins)
            cst = rcst * ins + cst * (1.0 - ins)
            sh = rsh * ins

        # Exact latitude-twin micro-rippled living ocean!
        r0 = 90.0 - np.abs(la)
        gx = r0 * np.cos(np.radians(lo))
        gy = r0 * np.sin(np.radians(lo))
        T = lambda n, s_, a_, b_: cv2.remap(n, np.mod(gx * s_ + a_, 1023).astype(f32),
                                            np.mod(gy * s_ + b_, 1023).astype(f32), cv2.INTER_LINEAR)
        fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - 0.6), 0.35, 1.0))
        rp = (T(self.n1, 26, t * 5.0, t * 2.0) * 0.22
              + T(self.n2, 30, -t * 7.0, t * 4.0) * 0.30 * fade
              + T(self.n3, 34, t * 6.0, -t * 5.0) * 0.10 * fade)[..., None]

        # Sample CLEAN EDT-inpainted NOAA OISST v2.1 anomaly (ZERO -9.99 land halos!)
        atx = (((lo + 180.0) / 360.0) * 2048.0 - 0.5).astype(f32)
        aty = (((90.0 - la) / 180.0) * 1024.0 - 0.5).astype(f32)
        a_now = cv2.remap(self.anom_now, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        a_cool = cv2.remap(self.anom_cool, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        anom = a_cool * (1.0 - morph_u) + a_now * morph_u
        # Smooth tropical emphasis so high-latitude weather noise stays calm dusk indigo
        trop_w = np.exp(-((la / 40.0) ** 4)) * sst_op
        sea_rgb = sea_colour_v5(anom * trop_w)

        sea = sea_rgb * (1.0 + rp * 0.088)
        px = (X * cam.f / W * 2.0).astype(f32)
        py = ((cam.cy - Y * cam.f) / H).astype(f32)
        path = np.exp(-(((px * 0.8 + 0.10) / 0.64) ** 2 + ((py - 0.58) / 0.32) ** 2))[..., None]
        sea = sea * (1.0 + path * 0.20) + path * np.clip(rp * 0.5 - 0.12, 0.0, 1.2) ** 2 * A(214, 198, 226) * 0.42
        # Exact latitude-twin misty sea-shelf coastal halo!
        sea += cst * A(128, 122, 162) * 0.32

        # Exact latitude-twin land relief & warm dusk Lambert shading
        sv = np.array(sun_vec, f32)
        sv /= np.linalg.norm(sv)
        lamb = np.clip((p @ sv) * 0.34 + 0.75, 0.52, 1.08).astype(f32)[..., None]
        lum = day.mean(-1, keepdims=True) / 255.0
        gnd = day * (0.60 + 0.12 * lum) * (1.0 + sh * (1.42 + 0.48 * lum)) * lamb
        out = sea * lamb * (1.0 - lnd) + gnd * lnd

        # Crisp pinpoint NASA Black Marble city lights with soft amber halo
        bl = cv2.GaussianBlur(lit, (0, 0), 3.0 * ss)[..., None]
        out += (lit * A(255, 206, 128) * 1.15 + bl * A(190, 112, 52) * 0.88)

        # Atmospheric Rayleigh limb veil
        vis = np.clip(-(d * p).sum(-1), 0.0, 1.0).astype(f32)
        am = (1.0 - np.exp(-0.044 / np.maximum(vis, 0.04)))[..., None]
        out = out * (1.0 - am * 0.74) + A(92, 98, 178) * am * 0.74
        aa = np.clip((1.0 - per) * cam.f * ss / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0).astype(f32)[..., None] * (b < 0.0)[..., None]
        out = out * aa + sky * (1.0 - aa)

        # Razor-thin 16x-AA Natural Earth 50m champagne-gold vector coastlines (drawn AT SS=1.5, fast polylines!)
        lay = np.zeros((h, w), np.uint8)
        lw_ = max(1, int(round(1.30 * ss)))
        for vecs in self.coast_vecs:
            vx, vy, vvis = cam.project_vecs(vecs)
            if vvis.sum() < 2:
                continue
            vx_s, vy_s = vx * ss, vy * ss
            if vx_s.max() < -40 or vx_s.min() > w + 40 or vy_s.max() < -40 or vy_s.min() > h + 40:
                continue
            ok_e = vvis[:-1] & vvis[1:] & ((np.abs(vx_s[1:] - vx_s[:-1]) + np.abs(vy_s[1:] - vy_s[:-1])) < 140 * ss)
            if not ok_e.any():
                continue
            pts = np.round(np.stack([vx_s, vy_s], 1) * 16.0).astype(np.int32)
            # Group contiguous True runs into cv2.polylines calls (10x faster than per-segment cv2.line!)
            breaks = np.flatnonzero(~ok_e)
            st = 0
            for br in breaks:
                if br > st:
                    cv2.polylines(lay, [pts[st:br + 1]], False, 255, lw_, cv2.LINE_AA, 4)
                st = br + 1
            if len(pts) - 1 > st:
                cv2.polylines(lay, [pts[st:]], False, 255, lw_, cv2.LINE_AA, 4)
        cl = (lay.astype(f32) / 255.0) * aa[..., 0]
        cg = cv2.GaussianBlur(cl, (0, 0), 4.8 * ss)
        cd = cv2.GaussianBlur(cl, (0, 0), 2.4 * ss)
        out *= 1.0 - np.clip(cd * 0.44, 0.0, 0.34)[..., None]
        out += cg[..., None] * A(*COAST_GLOW) * 0.46
        out = out * (1.0 - cl[..., None] * 0.84) + A(*COAST_CORE) * (cl[..., None] * 0.84)

        # Gentle bloom + exact latitude-twin tone curve + INTER_AREA crisp downsample!
        hi = np.clip(out - 190.0, 0.0, None)
        out = out + cv2.GaussianBlur(hi, (0, 0), 8.0 * ss) * 0.48
        im = cv2.resize(out.astype(f32), (W, H), interpolation=cv2.INTER_AREA)
        return 255.0 * (1.0 - np.exp(-np.clip(im, 0.0, None) / 255.0 * 1.35)) / (1.0 - math.exp(-1.35)) * 0.98

    def draw_winds_silk(self, im, cam, t, direction=-1.0, strength=1.0, alpha=0.72, lon0=-178.0, lon1=-82.0):
        """Whisper-fine, silky luminous wind filaments (NO chunky yellow scratch-bars!)."""
        if alpha <= 0.02 or abs(strength) <= 0.03:
            return
        if direction < -0.5:
            col = COLD
        elif direction > 0.5:
            col = (255, 224, 162)
        else:
            wm = (direction + 0.5)
            col = tuple(int(COLD[i] * (1.0 - wm) + 245 * wm) for i in range(3))
        segs = []
        span = lon1 - lon0
        for g in self.gusts:
            la0 = -16.0 + 32.0 * g[0]
            u = (g[1] + direction * t * (0.09 + 0.06 * g[2]) * max(0.3, abs(strength))) % 1.0
            tlen = 0.13 + 0.09 * g[3]
            pts, als = [], []
            qs = np.linspace(max(0.0, u - tlen) if direction > 0 else u,
                             u if direction > 0 else min(1.0, u + tlen), 14)
            for q in qs:
                lo = lon0 + span * q
                la = la0 * (0.90 + 0.10 * math.cos(q * math.pi)) + 0.7 * math.sin(t * 0.9 + g[4] * 6.28 + q * 4.8)
                x, y, vis = cam.project(la, lo, 0.004)
                if not vis:
                    continue
                pts.append((x, y))
                rel = (q - (u - tlen)) / tlen if direction > 0 else ((u + tlen) - q) / tlen
                als.append(max(0.0, min(1.0, rel)) * (math.sin(math.pi * u) ** 0.6) * 0.72 * alpha * (0.45 + 0.55 * g[2]))
            if len(pts) >= 2:
                segs.append((pts, als, 1.15 + 0.85 * g[5], col))
        strokes_2x(im, segs, blur=3.0, gain=0.88)

    def draw_teleconnections(self, im, cam, t, alpha=1.0):
        if alpha <= 0.02:
            return
        segs = []
        for arcs, col_b, col_h in [(self.rain_arcs, COLD, (226, 244, 255)), (self.dry_arcs, COAST_GLOW, (255, 236, 190))]:
            for idx, vecs in enumerate(arcs):
                sx, sy, sv = cam.project_vecs(vecs)
                if np.sum(sv) < 5:
                    continue
                pts = list(zip(sx[sv].tolist(), sy[sv].tolist()))
                segs.append((pts, [0.42 * alpha] * len(pts), 2.8, col_b))
                u = (t * 0.30 + idx * 0.28) % 1.0
                i1 = max(2, int(u * (len(vecs) - 1)))
                i0 = max(0, i1 - 24)
                psx, psy, psv = cam.project_vecs(vecs[i0:i1 + 1])
                if np.sum(psv) >= 2:
                    ppts = list(zip(psx[psv].tolist(), psy[psv].tolist()))
                    lf = math.sin(math.pi * u) ** 0.5
                    pals = [(k / max(1, len(ppts) - 1)) ** 1.4 * lf * alpha for k in range(len(ppts))]
                    segs.append((ppts, pals, 4.6, col_h))
        strokes_2x(im, segs, blur=4.8, gain=1.0)

    def draw_equator(self, im, cam, alpha=0.34):
        px, py, vis = cam.project_vecs(self.eq_vecs)
        segs = []
        for i in range(0, len(px) - 1, 2):
            if i % 6 >= 4:
                continue
            if vis[i] and vis[i + 1] and -60 <= px[i] <= W + 60 and 80 <= py[i] <= H - 80:
                segs.append(([(float(px[i]), float(py[i])), (float(px[i + 1]), float(py[i + 1]))],
                             [alpha, alpha], 1.3, COAST_CORE))
        strokes_2x(im, segs, blur=1.8, gain=0.72)

    def draw_thermal_bar(self, im, y0, a=1.0):
        """Sleek delicate thermal legend bar using exact sea_colour_v5."""
        bw, bh = 360, 10
        bx0 = W // 2 - bw // 2
        xs_b = np.linspace(-4.0, 6.2, bw, dtype=f32)[None, :].repeat(bh, axis=0)
        comp = sea_colour_v5(xs_b)
        msk_im = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(msk_im).rounded_rectangle([0, 0, bw, bh], 5, fill=255)
        mk = (np.asarray(msk_im).astype(f32) / 255.0)[..., None] * a
        reg = im[y0:y0 + bh, bx0:bx0 + bw]
        reg[:] = reg * (1.0 - mk) + comp * mk
        # Hairline outline for razor crispness
        rim = Image.new("L", (bw + 2, bh + 2), 0)
        ImageDraw.Draw(rim).rounded_rectangle([0, 0, bw + 1, bh + 1], 6, outline=255, width=1)
        rmk = (np.asarray(rim).astype(f32) / 255.0)[..., None] * (0.28 * a)
        rreg = im[y0 - 1:y0 + bh + 1, bx0 - 1:bx0 + bw + 1]
        rreg[:] = rreg * (1.0 - rmk) + A(*PAPER) * rmk
        text_halo(im, (bx0 - 18, y0 + bh // 2), "−4°C", 30, COLD, a, "rm", sh=0.95)
        text_halo(im, (bx0 + bw + 18, y0 + bh // 2), "+6°C", 30, GOLD, a, "lm", sh=0.95)

    def render_split_fullbleed(self, t):
        """FULL-BLEED 9:16 california-twin split-screen: Dec 2021 (left) | Dec 2026 (right)!"""
        u = ease5((t - 4.30) / 7.30)
        # Zoomed right in so the Pacific & Americas fill 100% of the 1080x1920 canvas edge-to-edge!
        cam_p = Cam(1.0, -109.0 + 3.0 * u, 0.78, 42.0, 990.0)
        im_l = self.render_earth(t, cam_p, morph_u=0.0, sst_op=1.0)
        self.draw_equator(im_l, cam_p, alpha=0.38)
        self.draw_winds_silk(im_l, cam_p, t, direction=-1.0, strength=1.10, alpha=0.80)

        im_r = self.render_earth(t, cam_p, morph_u=1.0, sst_op=1.0)
        self.draw_equator(im_r, cam_p, alpha=0.38)
        self.draw_winds_silk(im_r, cam_p, t, direction=+1.0, strength=0.95, alpha=0.78)

        # Combine straight down x = 540 with crisp california-twin vertical crease!
        im = np.empty_like(im_l)
        im[:, :W // 2] = im_l[:, :W // 2]
        im[:, W // 2:] = im_r[:, W // 2:]
        im *= 1.0 - np.exp(-((np.arange(W, dtype=f32) - W / 2.0) / 4.5) ** 2)[None, :, None] * 0.88
        scrim(im, 280, 260, 0.56)
        scrim(im, 1480, 220, 0.45)

        a_in = ease5((t - 4.45) / 0.40)
        text_halo(im, (W // 2, 266), "Compare five years.", 92, PAPER, a_in, face=GLOOCK, sh=0.95)
        text_halo(im, (W // 2, 352), "Same ocean, two worlds.", 36, GOLD, a_in, sh=0.95)

        text_halo(im, (W // 4, 1348), "Dec 2021", 60, COLD, a_in, face=GLOOCK, sh=1.0)
        text_halo(im, (W // 4, 1408), "← Normal trades", 30, COLD, a_in, sh=1.0)
        text_halo(im, (W * 3 // 4, 1348), "Dec 2026", 60, GOLD, a_in, face=GLOOCK, sh=1.0)
        text_halo(im, (W * 3 // 4, 1408), "Warmth floods east →", 30, GOLD, a_in, sh=1.0)
        return im

    def render_globe_scene(self, t, is_cover=False):
        if not is_cover and 4.30 <= t < 11.60:
            im = self.render_split_fullbleed(t)
        elif is_cover or t < 4.30:
            # Monumental london-calgary style globe — sweeps boldly edge-to-edge!
            u = 0.0 if is_cover else ease5(t / 4.30)
            cam = Cam(-1.5, -118.0 + 3.0 * u, 1.84, 40.0, 1255.0 - 8.0 * u)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0)
            self.draw_equator(im, cam, alpha=0.35)
            self.draw_winds_silk(im, cam, t, direction=+1.0, strength=0.65, alpha=0.58)
            ha = 1.0 if is_cover else (1.0 - ease5((t - 3.85) / 0.40))
            text_halo(im, (W // 2, 338), "Right now, this sea", 102, COLD, ha, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 440), "is up to 6°C too warm.", 94, PAPER, ha, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 526), "And it's reshaping Earth's weather.", 36, GOLD, ha, sh=0.98)
            self.draw_thermal_bar(im, 1548, a=ha)
        elif t < 17.30:
            # Act 3: Monumental live slosh morph (Dec 2021 -> Dec 2026)
            morph_u = ease5((t - 12.10) / 3.90)
            w_dir = -1.0 + 2.0 * ease5((t - 11.90) / 3.10)
            cam = Cam(-1.0, -132.0 + 8.0 * ease5((t - 11.60) / 5.70), 1.92, 40.5, 1185.0)
            im = self.render_earth(t, cam, morph_u=morph_u, sst_op=1.0)
            self.draw_equator(im, cam, alpha=0.36)
            self.draw_winds_silk(im, cam, t, direction=w_dir, strength=0.88, alpha=0.78)
            ta = ease5((t - 11.80) / 0.40)
            text_halo(im, (W // 2, 294), "The great slosh.", 104, PAPER, ta, face=GLOOCK, sh=0.98)
            val = -1.04 * (1.0 - morph_u) + 3.66 * morph_u
            col = COLD if val < 0 else GOLD
            text_halo(im, (W // 2, 1340), f"{val:+.1f}°C", 78, col, ta, sh=1.0)
            lbl = "Dec 2021 cool baseline" if morph_u < 0.25 else ("Dec 2026 El Niño peak" if morph_u > 0.94 else "Niño-3.4  ·  warming eastward")
            text_halo(im, (W // 2, 1412), lbl, 32, PAPER, ta * 0.96, sh=0.95)
        elif t < 25.80:
            # Act 4: Ultra-crisp Peru / Ecuador / Galapagos macro (exact california-twin ring!)
            u = ease5((t - 17.30) / 8.50)
            cam = Cam(-5.5, -83.5 + 2.0 * u, 0.86 - 0.04 * u, 39.0, 1040.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0)
            self.draw_equator(im, cam, alpha=0.40)
            self.draw_winds_silk(im, cam, t, direction=+1.0, strength=0.45, alpha=0.36)
            # Razor-clean glowing Nino-1+2 box
            px, py, vis = cam.project_vecs(self.nino12_box)
            if np.sum(vis) >= 3:
                bpts = list(zip(px[vis].tolist(), py[vis].tolist()))
                strokes_2x(im, [(bpts, [0.92] * len(bpts), 3.0, COAST_CORE)], blur=5.5, gain=0.95)
            na = ease5(min(1.0, (t - 17.50) / 0.45, (25.60 - t) / 0.35))
            scrim(im, 270, 220, 0.45)
            text_halo(im, (W // 2, 294), "El Niño.", 122, GOLD, na, face=GLOOCK, sh=1.0)
            cx_b, cy_b, cvis = cam.project(-5.0, -85.0)
            if cvis:
                text_halo(im, (cx_b, cy_b - 6), "+6.0°C", 54, PAPER, na, face=INTER_B, sh=1.0)
                text_halo(im, (cx_b, cy_b + 48), "above normal", 28, PAPER, na * 0.96, sh=1.0)
            bx, by, bvis = cam.project(-10.0, -85.0)
            if bvis:
                text_halo(im, (bx, by + 44), "Niño-1+2  ·  Off Peru", 36, GOLD, na, "mm", sh=1.0)
            for glt, glo, gtxt, side in [(-12.2, -73.0, "Peru", "l"), (-1.5, -77.6, "Ecuador", "l"), (1.8, -91.2, "Galápagos", "m")]:
                gx, gy, gvis = cam.project(glt, glo)
                if gvis:
                    if side != "m":
                        dot_glow(im, gx, gy, 8, COAST_CORE, na)
                    text_halo(im, (gx + (22 if side == "l" else 0), gy), gtxt, 40, PAPER, na, side, sh=1.0)
        elif t < 36.20:
            # Act 5: Sweeping Pacific horizon ripples
            u = ease5((t - 25.80) / 10.40)
            cam = Cam(2.0, -178.0 + 10.0 * u, 2.26, 42.0, 1110.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=0.95)
            self.draw_equator(im, cam, alpha=0.35)
            ta = ease5(min(1.0, (t - 26.05) / 0.50, (35.95 - t) / 0.40))
            self.draw_teleconnections(im, cam, t, alpha=ta)
            text_halo(im, (W // 2, 294), "One warm engine.", 100, PAPER, ta, face=GLOOCK, sh=0.98)
            for rlt, rlo, rtxt, rsub, rcol, anc, dx in [
                (-16.0, 146.0, "Indonesia & Aus", "Hotter & drier", WARM, "lm", 22),
                (25.0, -106.0, "Americas", "Heavier rains", COLD, "rm", -22),
            ]:
                rx, ry, rvis = cam.project(rlt, rlo)
                if rvis:
                    dot_glow(im, rx, ry, 7, rcol, ta)
                    text_halo(im, (rx + dx, ry - 20), rtxt, 38, PAPER, ta, anc, sh=1.0)
                    text_halo(im, (rx + dx, ry + 22), rsub, 32, rcol, ta, anc, sh=1.0)
        else:
            # Act 6: Monumental globe + sleek razor-crisp 4-bar peak comparison (NO "send this" CTA!)
            u = ease5((t - 36.20) / 1.80)
            cam = Cam(1.0, -134.0 + 8.0 * u, 1.98, 41.0, 1085.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0)
            self.draw_equator(im, cam, alpha=0.32)
            self.draw_winds_silk(im, cam, t, direction=+1.0, strength=0.45, alpha=0.34)
            ba = ease5((t - 36.40) / 0.45)
            scrim(im, 1345, 220, 0.52)
            text_halo(im, (W // 2, 286), "Since 1981.", 112, GOLD, ba, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 378), "NOAA weekly Niño-3.4 peak  ·  1991–2020 base", 28, STONE, ba, sh=0.95)
            items = [("1982", 2.6, STONE), ("1997", 2.3, STONE), ("2015", 3.0, WARM), ("2026", 3.6, GOLD)]
            y_base, max_h = 1406, 120.0
            xs = [W // 2 - 270, W // 2 - 90, W // 2 + 90, W // 2 + 270]
            im[y_base:y_base + 2, xs[0] - 64:xs[-1] + 64] = (
                im[y_base:y_base + 2, xs[0] - 64:xs[-1] + 64] * 0.45 + A(*PAPER) * 0.55)
            for i, ((yr, val, col), x) in enumerate(zip(items, xs)):
                grow = ease_out3((t - 36.45 - i * 0.16) / 0.85)
                bh = max(4, int(round(max_h * (val / 3.6) * grow)))
                bw = 62
                bm = Image.new("L", (bw, bh), 0)
                ImageDraw.Draw(bm).rounded_rectangle([0, 0, bw - 1, bh - 1], 8, fill=255)
                m_a = (np.asarray(bm).astype(f32) / 255.0)[..., None] * (0.94 if yr == "2026" else 0.72) * ba
                reg = im[y_base - bh:y_base, x - bw // 2:x + bw // 2]
                reg[:] = reg * (1.0 - m_a) + A(*col) * m_a
                text_halo(im, (x, y_base - bh - 30), f"+{val:.1f}°C", 38 if yr == "2026" else 32, col, ba * min(1.0, grow * 1.4), sh=0.98)
                text_halo(im, (x, y_base + 30), yr, 32, PAPER if yr == "2026" else STONE, ba, sh=0.95)

        # Clean bold captions (auto-fit 900px width)
        if not is_cover:
            for a_c, b_c, txt in CAPTIONS:
                if a_c <= t <= b_c:
                    al = ease5(min(1.0, (t - a_c) / 0.22, (b_c - t) / 0.22))
                    f_sz = int(min(48, 48 * 900 / max(1.0, font(INTER_B, 48).getlength(txt))))
                    text_halo(im, (W // 2, 1516), txt, f_sz, PAPER, al, sh=1.0)
                    break

        # Whisper-clean single brand line (NO cluttered tiny source text cutting over Peru!)
        text_halo(im, (W // 2, 1676 if (is_cover or t < 4.30) else 1598), "warmsector.com", 32, PAPER, 0.92, sh=0.78)

        # Silky dip-to-plum across chapter cuts
        if not is_cover:
            for ct, half_d in CHAPTER_DIPS:
                d = abs(t - ct)
                if d < half_d:
                    blk = 1.0 - ease5(d / half_d)
                    im = im * (1.0 - blk) + A(*BG_INK) * blk

        # Whisper-clean dither (0.45 sigma prevents 8-bit gradient banding without ANY noise grain!)
        rng_d = np.random.default_rng(int(round(t * FPS)) + 7)
        dith = rng_d.normal(0.0, 0.45, (H // 2, W // 2, 1)).astype(f32)
        im += cv2.resize(dith, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        return np.clip(im, 0.0, 255.0).astype(np.uint8)

    def render_close(self, t):
        assert self.print_close_src is not None
        lt = max(0.0, t - XF_START)
        a = ease5(lt / 0.85)
        frame = Image.new("RGBA", (W, H), BG_INK + (255,))
        im = np.asarray(frame.convert("RGB"), dtype=f32)
        text_halo(im, (W // 2, 248), "Every sunrise, storm and season of your town", 31, STONE, a, sh=0.4)
        text_halo(im, (W // 2, 344), "A year of skies.", 98, PAPER, a, face=GLOOCK, sh=0.5)
        frame = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA")

        pw = 880
        src = self.print_close_src
        z = 1.0 + 0.036 * ease5(lt / 7.8)
        sw, sh = src.size
        cw, ch = sw / z, sh / z
        framed = src.crop(((sw - cw) / 2, (sh - ch) / 2, (sw + cw) / 2, (sh + ch) / 2)).resize((pw, pw), Image.LANCZOS).convert("RGBA")
        px, py = (W - pw) // 2, 438
        sh_ov = Image.new("RGBA", (pw + 80, pw + 80), (0, 0, 0, 0))
        ImageDraw.Draw(sh_ov).rounded_rectangle([40, 56, pw + 40, pw + 56], 16, fill=(4, 4, 10, int(190 * a)))
        frame.alpha_composite(sh_ov.filter(ImageFilter.GaussianBlur(22)), (px - 40, py - 40))
        msk = Image.new("L", (pw, pw), 0)
        ImageDraw.Draw(msk).rounded_rectangle([0, 0, pw, pw], 14, fill=int(255 * a))
        frame.paste(framed, (px, py), msk)

        im2 = np.asarray(frame.convert("RGB"), dtype=f32)
        text_halo(im2, (W // 2, 1412), "Drawn from real weather data.", 38, STONE, a, sh=0.4)
        text_halo(im2, (W // 2, 1486), "warmsector.com", 50, GOLD, a, sh=0.5)
        frame = Image.fromarray(np.clip(im2, 0, 255).astype(np.uint8)).convert("RGBA")
        wmc = self.wm_lg.copy()
        wmc.putalpha(wmc.getchannel("A").point(lambda v: int(v * a)))
        frame.alpha_composite(wmc, (W // 2 - wmc.width // 2, 1562))
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        return self.render_close(t + 0.45)


def run_check_only():
    w = ElNinoWorldV5()
    out_cover = os.path.join(HERE, "cover-elnino-v5.jpg")
    out_feed = os.path.join(HERE, "cover-elnino-v5-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-elnino-v5.jpg")
    out_split = os.path.join(HERE, "check-elnino-v5-split.jpg")
    out_peru = os.path.join(HERE, "check-elnino-v5-peru.jpg")

    cov_arr = w.render_globe_scene(0.0, is_cover=True)
    cov = Image.fromarray(cov_arr)
    cov.save(out_cover, quality=95)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=94)
    print("Saved v5 cover & 4:5 crop", flush=True)

    # Full-res inspection stills of the two signature shots (reused in sheet!)
    sp_arr = w.render_globe_scene(7.5)
    Image.fromarray(sp_arr).save(out_split, quality=95)
    pe_arr = w.render_globe_scene(20.5)
    Image.fromarray(pe_arr).save(out_peru, quality=95)
    print("Saved v5 split & peru stills", flush=True)

    pre = {7.5: sp_arr, 20.5: pe_arr}
    ts = [0.0, 7.5, 14.8, 20.5, 29.8, 39.2, 42.2, 43.95, 47.5]
    lbs = [
        "0.0s · Cover Hook", "7.5s · FULL-BLEED Split", "14.8s · Slosh Morph",
        "20.5s · Peru 24px/deg", "29.8s · Pacific Ripples", "39.2s · 4-Bar Peak",
        "42.2s · Poetic Close", "43.95s · Dip-to-plum", "47.5s · A year of skies.",
    ]
    pre[0.0] = cov_arr
    tw, th, pad = 340, 604, 14
    sheet = Image.new("RGB", (tw * 3 + pad * 4, th * 3 + pad * 4), BG_INK)
    dr = ImageDraw.Draw(sheet)
    lf = font(INTER_B, 19)
    for i, (ct, lb) in enumerate(zip(ts, lbs)):
        arr = pre[ct] if ct in pre else w.render_frame(ct)
        fr = Image.fromarray(arr).resize((tw, th), Image.LANCZOS)
        r, c = divmod(i, 3)
        x, y = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(fr, (x, y))
        dr.rounded_rectangle([x + 8, y + 8, x + 280, y + 36], 6, fill=(12, 10, 20))
        dr.text((x + 14, y + 11), lb, font=lf, fill=PAPER)
    sheet.save(out_sheet, quality=93)
    print("Saved v5 check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = ElNinoWorldV5()
    # Exact bt709 + crf 14 shard encode (zero matrix shift, zero mush!)
    cmd = [
        ff, "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "14",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-vf", "scale=out_color_matrix=bt709",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        proc.stdin.write(w.render_globe_scene(fi / FPS).tobytes())
        if (fi - f0) % 10 == 0 or fi == f1 - 1:
            print(f"[part {ci:02d}] {fi - f0 + 1}/{f1 - f0} ({fi / FPS:.2f}s)", flush=True)
    proc.stdin.close()
    assert proc.wait() == 0, f"encode failed for part {ci}"
    print(f"DONE {out_mp4} ({os.path.getsize(out_mp4)/1048576:.2f} MB)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--check-only":
        run_check_only()
    elif len(sys.argv) == 5 and sys.argv[1] == "--part":
        run_shard(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        print("Usage: --check-only  OR  --part i n out_dir")
        sys.exit(2)
