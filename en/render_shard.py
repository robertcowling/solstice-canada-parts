"""render_elnino_v4.py: Flagship 'california-twin'-grade El Nino Reel!
"Right now, this sea is 6°C too warm." (Real NOAA OISST v2.1 Dec 2026 vs Dec 2021)

Visual craft upgrades inspired directly by `latitude-twin` (california-twin):
- Animated multi-scale rippling sunlit ocean surface (n1, n2, n3 seamless noise!)
- Rich plum-mauve-indigo twilight atmosphere + periwinkle/lavender rim corona
- Glowing champagne-gold coastal shoreline edges (core + wide amber bloom + dark halo!)
- 2x-supersampled `strokes()` light engine for juicy trade winds & weather arcs!
- Signature `california-twin` SIDE-BY-SIDE SPLIT-SCREEN (Act 2: Dec 2021 Normal | Dec 2026 El Nino!)
- Massive, unapologetically mobile-readable typography (`Gloock 106` cover, `38-46px` map labels,
  `48px` captions, double-layered navy halo shadow blur 2.6 + 13 — ZERO dark boxes!)
- NO "send this to someone" statement anywhere — pure awe-struck documentary close!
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
if os.path.exists(os.path.join(HERE, "data/day_4k.jpg")):
    RUNNER_MODE = True
    DATA_DIR = os.path.join(HERE, "data")
    DAY_WORLD = os.path.join(DATA_DIR, "day_4k.jpg")
    NIGHT_WORLD = os.path.join(DATA_DIR, "night_4k.jpg")
    H_WORLD = os.path.join(DATA_DIR, "h_2k.npz")
    ENSO_PATH = os.path.join(DATA_DIR, "enso_data.npz")
    FACTS_PATH = os.path.join(DATA_DIR, "facts.json")
    FONTS_DIR = os.path.join(HERE, "fonts")
    GLOOCK = os.path.join(FONTS_DIR, "Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(HERE, "wordmark.png")
    PRINT_CLOSE_PATH = None
else:
    RUNNER_MODE = False
    ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
    NYC_DATA = os.path.join(ROOT, "marketing/instagram/new-year-story/data")
    DAY_WORLD = os.path.join(NYC_DATA, "day/world.jpg")
    NIGHT_WORLD = os.path.join(NYC_DATA, "night/world.jpg")
    H_WORLD = os.path.join(NYC_DATA, "h_world.npz")
    ENSO_PATH = os.path.join(HERE, "data/enso_data.npz")
    FACTS_PATH = os.path.join(HERE, "data/facts.json")
    FONTS_DIR = os.path.join(ROOT, "studio/jobs/history/fonts/static")
    GLOOCK = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
    PRINT_CLOSE_PATH = os.path.join(ROOT, "products/shop/skies-dusk-framed.jpg")

W, H, FPS = 1080, 1920, 30
GLOBE_DUR = 44.5
XF_START = 43.55
TOTAL_DUR = 51.50
N_GLOBE = int(round(GLOBE_DUR * FPS))
f32 = np.float32
A = lambda *v: np.array(v, f32)

# Signature california-twin warm-plum / gold / glacial-ice palette!
BG_INK = (17, 13, 32)
PAPER = (255, 250, 242)
STONE = (218, 212, 226)
COLD = (176, 208, 255)
GOLD = (255, 214, 140)
WARM = (255, 178, 120)
COPPER_CORE = (255, 234, 184)
COPPER_GLOW = (255, 168, 78)

# Crisp dip-to-plum chapter cuts (zero dizzying whip-pans!)
CHAPTER_DIPS = [
    (4.30, 0.28),    # Act 1 (Full Hook) -> Act 2a (Split-screen Normal | El Nino!)
    (11.60, 0.26),   # Act 2a (Split)    -> Act 2b (Full-frame live slosh morph!)
    (17.10, 0.28),   # Act 2b (Morph)    -> Act 3 (Macro Peru / Ecuador / Nino-1+2!)
    (25.60, 0.28),   # Act 3 (Peru)      -> Act 4 (Full Pacific global ripples!)
]

CAPTIONS = [
    (4.55, 11.35, "Trade winds stall — warmth floods east."),
    (11.95, 16.75, "8,000 miles across the Pacific."),
    (17.45, 21.80, "Arriving off Peru right at Christmas."),
    (22.00, 25.25, "Named El Niño — the Christ Child."),
    (25.95, 30.80, "It shifts rain and storm tracks globally."),
    (31.00, 35.80, "Wetter Americas. Drier Asia & Australia."),
    (36.35, 39.95, "Highest weekly peak since 1981."),
    (40.15, 43.30, "One ocean — felt around the world."),
]


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ease_out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def ll_to_vec(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)


def make_cam(center_lat, center_lon, dist, fov=38.0, screen_cy=1010.0):
    u = ll_to_vec(center_lat, center_lon)
    pole = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = u * (1.0 + dist)
    F = -u
    R = np.cross(F, pole)
    R /= np.linalg.norm(R)
    U = np.cross(R, F)
    f = (W / 2.0) / math.tan(math.radians(fov / 2.0))
    return c, R, U, F, f, screen_cy


def project_vec(cam, vecs):
    c, R, U, F, f, cy = cam
    q = vecs - c[None, :]
    z = q @ F
    vis = (z > 0.0) & (((c[None, :] - vecs) * vecs).sum(axis=1) > 0.022)
    z_safe = np.where(z > 1e-4, z, 1.0)
    x = W / 2.0 + f * (q @ R) / z_safe
    y = cy - f * (q @ U) / z_safe
    return x, y, vis


def font(path, size, _c={}):
    k = (path, int(round(size)))
    if k not in _c:
        _c[k] = ImageFont.truetype(path, k[1])
    return _c[k]


def text_halo(im, xy, s, size, col=PAPER, a=1.0, anchor="mm", face=INTER_B, sh=0.95):
    """Exact california-twin double-blurred navy halo text on float RGB (0..255) — ZERO boxes!"""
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
    # california-twin signature double navy halo!
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.8) * 1.75 + cv2.GaussianBlur(m, (0, 0), 13.0) * 1.55, 0.0, 1.0) * sh
    x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
    r = im[y0:y1, x0:x1]
    k = s1[q][..., None] * a
    r *= (1.0 - k)
    r += k * A(8, 16, 40) * 0.86
    mk = m[q][..., None] * a
    r *= (1.0 - mk)
    r += mk * A(*col)


def dot_glow(im, x, y, r, col, a):
    """california-twin glowing place dot with crisp white-hot core!"""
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
    s += (np.exp(-(d / (r * 2.4)) ** 2) * 0.50 * a)[..., None] * A(*col)
    k = (np.clip(r - d + 0.5, 0.0, 1.0) * a)[..., None]
    s *= (1.0 - k)
    s += k * A(*col)
    k2 = (np.clip(r * 0.48 - d + 0.5, 0.0, 1.0) * a)[..., None]
    s *= (1.0 - k2)
    s += k2 * 255.0


def strokes_2x(im, segs_list, blur=4.5, gain=1.0):
    """Exact california-twin 2x-supersampled glowing light stroke engine (INTER_AREA + screen blend)!"""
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
    g = l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.75 if blur > 0 else 0.0)
    im[:] = im + g * np.clip(1.0 - im / 305.0, 0.16, 1.0)


def ssta_to_overlay_rgb(anom):
    """california-twin-harmonized thermal colourway: deep cornflower-indigo -> glacial ice vs
       warm plum-terracotta -> burnished copper -> molten amber -> champagne gold!"""
    a = np.clip(anom, -5.5, 6.8)
    w = np.clip((a - 0.42) / 5.70, 0.0, 1.0)
    w_s = w ** 0.86
    r_w = np.clip(0.50 + 0.48 * (w_s ** 0.55), 0.0, 0.98)
    g_w = np.clip(0.14 + 0.46 * (w_s ** 1.12) + 0.18 * np.clip((w_s - 0.55) / 0.45, 0.0, 1.0), 0.0, 0.78)
    b_w = np.clip(0.10 + 0.10 * w_s + 0.28 * np.clip((w_s - 0.62) / 0.38, 0.0, 1.0), 0.0, 0.48)
    warm_rgb = np.stack([r_w, g_w, b_w], axis=-1) * 255.0
    warm_a = np.clip((a - 0.45) / 4.20, 0.0, 1.0) ** 0.76 * 0.92

    c = np.clip((-a - 0.42) / 3.60, 0.0, 1.0)
    c_s = c ** 0.80
    r_c = np.clip(0.12 + 0.28 * (c_s ** 1.35), 0.0, 0.46)
    g_c = np.clip(0.32 + 0.44 * c_s, 0.0, 0.78)
    b_c = np.clip(0.68 + 0.32 * (c_s ** 0.65), 0.0, 1.00)
    cool_rgb = np.stack([r_c, g_c, b_c], axis=-1) * 255.0
    cool_a = np.clip((-a - 0.45) / 3.00, 0.0, 1.0) ** 0.80 * 0.88

    ov_rgb = np.where((a >= 0)[..., None], warm_rgb, cool_rgb)
    ov_a = np.where(a >= 0, warm_a, cool_a)
    return ov_rgb.astype(f32), ov_a.astype(f32)


def make_great_arc(lat0, lon0, lat1, lon1, bend_lat=0.0, n=120):
    dlo = ((lon1 - lon0 + 180.0) % 360.0) - 180.0
    us = np.linspace(0.0, 1.0, n)
    lats = lat0 + (lat1 - lat0) * us + bend_lat * np.sin(np.pi * us)
    lons = lon0 + dlo * us
    la_r, lo_r = np.radians(lats), np.radians(lons)
    return np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1)


class ElNinoWorldV4:
    def __init__(self):
        self.facts = json.load(open(FACTS_PATH, encoding="utf-8"))
        tw, th = 4096, 2048
        self.day = np.asarray(Image.open(DAY_WORLD).convert("RGB").resize((tw, th), Image.LANCZOS), dtype=np.uint8)
        ngt = np.asarray(Image.open(NIGHT_WORLD).convert("RGB").resize((tw, th), Image.LANCZOS), dtype=f32)
        self.lights = np.clip((ngt.max(axis=-1) - 80.0) / 138.0, 0.0, 1.0) ** 1.15
        h_arr = np.load(H_WORLD)["h"].astype(f32)
        self.elev = cv2.resize(h_arr, (tw, th), interpolation=cv2.INTER_AREA)
        self.land = np.clip((self.elev + 10.0) / 30.0, 0.0, 1.0)
        # Signature california-twin champagne-gold coastal shoreline glow edge!
        lb = cv2.GaussianBlur(self.land, (0, 0), 1.8)
        self.coast_edge = np.clip(4.0 * lb * (1.0 - lb) * 1.25, 0.0, 1.0) ** 1.25
        self.coast_glow = cv2.GaussianBlur(self.coast_edge, (0, 0), 4.5)

        # Animated seamless ocean ripple noises (straight from latitude-twin/globe.py!)
        r = np.random.default_rng(51)
        def mk_n(s, lo=4.0):
            q = r.standard_normal((512, 512)).astype(f32)
            pd = lambda a, k: cv2.GaussianBlur(np.pad(a, 64, mode="wrap"), (0, 0), k)[64:-64, 64:-64]
            a = pd(q, s) - 0.85 * pd(q, s * lo)
            return a / (a.std() + 1e-6)
        self.n1, self.n2 = mk_n(5.0), mk_n(1.8)

        # Real NOAA OISST v2.1 global 0.5-deg anomaly grids
        ed = np.load(ENSO_PATH)
        def embed_global(arr):
            a = arr.astype(f32)
            a = np.where(a > -40.0, a, 0.0)
            a = cv2.GaussianBlur(a, (0, 0), 1.2)
            full = np.zeros((1024, 2048), dtype=f32)
            a_flip = a[::-1, :]
            y0 = int(round((90.0 - 60.0) / 180.0 * 1024))
            y1 = int(round((90.0 - (-60.0)) / 180.0 * 1024))
            full[y0:y1, :] = cv2.resize(a_flip, (2048, y1 - y0), interpolation=cv2.INTER_CUBIC)
            return full
        self.anom_now = embed_global(ed["anom_now"])
        self.anom_cool = embed_global(ed["anom_cool"])

        # Seeded lush trade-wind ribbons (for 2x-supersampled strokes()!)
        rng = np.random.default_rng(2026)
        self.gusts = rng.random((120, 6))

        # Global teleconnection arcs
        self.rain_arcs = [
            make_great_arc(2.0, -135.0, -8.0, -79.0, bend_lat=-4.5),
            make_great_arc(4.0, -148.0, 30.0, -98.0, bend_lat=+11.5),
            make_great_arc(5.0, -158.0, 35.0, -120.0, bend_lat=+9.5),
        ]
        self.dry_arcs = [
            make_great_arc(-1.0, 168.0, -4.0, 118.0, bend_lat=+3.5),
            make_great_arc(-3.0, 174.0, -25.0, 147.0, bend_lat=-6.0),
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

        # Stars + subtle grain
        g = np.random.default_rng(3)
        sv = g.normal(size=(4600, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.random(4600) ** 5
        self.grain = (np.random.default_rng(2026).standard_normal((H, W, 1)).astype(f32) * 1.4)

        wm = Image.open(WORDMARK).convert("RGBA")
        self.wm_lg = wm.resize((220, int(round(wm.height * 220 / wm.width))), Image.LANCZOS)
        self.print_close_src = Image.open(PRINT_CLOSE_PATH).convert("RGB") if PRINT_CLOSE_PATH else None

    def render_earth(self, t, cam, morph_u=1.0, sst_op=1.0, gold_coast=0.72, sun_vec=(0.30, -0.25, 0.85)):
        """Returns float32 RGB HxWx3 (0..255) in the exact california-twin warm-plum sunlit style!"""
        c, R, U, F, f, cy = cam
        X, Y = np.meshgrid(((np.arange(W) + 0.5) - W / 2.0) / f,
                           (cy - (np.arange(H) + 0.5)) / f)
        d0 = F[0] + X * R[0] + Y * U[0]
        d1 = F[1] + X * R[1] + Y * U[1]
        d2 = F[2] + X * R[2] + Y * U[2]
        nr = np.sqrt(1.0 + X * X + Y * Y)
        d0, d1, d2 = d0 / nr, d1 / nr, d2 / nr
        b = d0 * c[0] + d1 * c[1] + d2 * c[2]
        cc = float(c @ c)
        disc = b * b - (cc - 1.0)
        hit = (disc > 0.0) & (b < 0.0)
        per = np.sqrt(np.maximum(cc - b * b, 1e-12))
        tt = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), -b)
        denom = np.where(hit, 1.0, per)
        P0 = ((c[0] + tt * d0) / denom).astype(f32)
        P1 = ((c[1] + tt * d1) / denom).astype(f32)
        P2 = ((c[2] + tt * d2) / denom).astype(f32)
        lat = np.degrees(np.arcsin(np.clip(P2, -1.0, 1.0))).astype(f32)
        lon = np.degrees(np.arctan2(P1, P0)).astype(f32)

        # Signature california-twin warm plum-indigo sky + periwinkle/lavender rim!
        yy = np.linspace(0.0, 1.0, H, dtype=f32)[:, None, None]
        sky = A(17, 13, 32) * (1.0 - yy) + A(32, 23, 52) * yy
        limb = np.where(b < 0.0, per - 1.0, 0.5).astype(f32)
        sky = (sky
               + np.exp(-np.maximum(limb, 0.0) / 0.011)[..., None] * A(128, 146, 244) * 0.96
               + np.exp(-np.maximum(limb, 0.0) / 0.062)[..., None] * A(78, 62, 142) * 0.88)

        if not hit.all():
            z = self.stars_v @ F
            k = z > 0.2
            sx = W / 2.0 + f * (self.stars_v[k] @ R) / z[k]
            sy = cy - f * (self.stars_v[k] @ U) / z[k]
            ok = (sx > 2) & (sx < W - 3) & (sy > 2) & (sy < H - 3)
            st = np.zeros((H, W), f32)
            np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), self.stars_m[k][ok] * 780.0 + 38.0)
            sky = sky + cv2.GaussianBlur(st, (0, 0), 0.72)[..., None] * A(0.95, 0.92, 1.0)

        out = sky
        if hit.any():
            tw, th = self.day.shape[1], self.day.shape[0]
            tx = (((lon + 180.0) / 360.0) * tw - 0.5).astype(f32)
            ty = (((90.0 - lat) / 180.0) * th - 0.5).astype(f32)
            dy = cv2.remap(self.day, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f32)
            lt = cv2.remap(self.lights, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            ld = cv2.remap(self.land, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            ce = cv2.remap(self.coast_edge, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            cg = cv2.remap(self.coast_glow, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            el = cv2.remap(self.elev, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            # Warm sunlit lambertian shading (gives land rich 3D warmth like california-twin!)
            sv = np.array(sun_vec, f32)
            sv /= np.linalg.norm(sv)
            lamb = np.clip((P0 * sv[0] + P1 * sv[1] + P2 * sv[2]) * 0.36 + 0.74, 0.48, 1.08)[..., None]
            gx = cv2.Sobel(el, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(el, cv2.CV_32F, 0, 1, scale=0.125)
            sh = np.clip((gx * -0.58 + gy * -0.48) / 1450.0, -0.55, 0.72)[..., None]

            lum = dy.mean(axis=-1, keepdims=True) / 255.0
            gnd = dy * (0.48 + 0.14 * lum) * A(0.86, 0.80, 0.90) * (1.0 + sh * (1.05 + 0.4 * lum)) * lamb + A(14, 10, 22)

            # Animated multi-scale rippling ocean + california-twin plum-mauve base sea!
            r0 = 90.0 - np.abs(lat)
            rx_ = r0 * np.cos(np.radians(lon))
            ry_ = r0 * np.sin(np.radians(lon))
            rp = (cv2.remap(self.n1, np.mod(rx_ * 14.0 + t * 4.5, 511.0).astype(f32),
                            np.mod(ry_ * 14.0 + t * 2.0, 511.0).astype(f32), cv2.INTER_LINEAR) * 0.52
                  + cv2.remap(self.n2, np.mod(rx_ * 20.0 - t * 6.0, 511.0).astype(f32),
                              np.mod(ry_ * 20.0 + t * 3.5, 511.0).astype(f32), cv2.INTER_LINEAR) * 0.48)[..., None]
            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea = (A(34, 42, 92) * (1.0 - 0.35 * dep) + A(18, 22, 56) * (0.35 * dep)) * (1.0 + rp * 0.095)

            # Broad glassy sheen glint dancing across wave crests
            px_g = (X * f / W * 2.0).astype(f32)
            py_g = ((cy - Y * f) / H).astype(f32)
            sheen = np.exp(-(((px_g * 0.85 + 0.05) / 0.72) ** 2 + ((py_g - 0.52) / 0.34) ** 2))[..., None]
            sea = sea * (1.0 + sheen * 0.20) + sheen * np.clip(rp * 0.55 - 0.12, 0.0, 1.2) ** 2 * A(210, 194, 224) * 0.36

            # Blend REAL NOAA OISST v2.1 anomaly onto living rippled sea!
            atx = (((lon + 180.0) / 360.0) * 2048.0 - 0.5).astype(f32)
            aty = (((90.0 - lat) / 180.0) * 1024.0 - 0.5).astype(f32)
            a_now = cv2.remap(self.anom_now, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            a_cool = cv2.remap(self.anom_cool, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            anom = a_cool * (1.0 - morph_u) + a_now * morph_u
            ov_rgb, ov_a = ssta_to_overlay_rgb(anom)
            trop_m = np.exp(-((lat / 39.0) ** 4))[..., None]
            ov_a = ov_a[..., None] * trop_m * sst_op
            sea = sea * (1.0 - ov_a) + (ov_rgb * (1.0 + rp * 0.085)) * ov_a

            # Subtle luminous isotherm contour rings (+1.5..+5.5°C / -1..-2°C)
            iso = np.zeros_like(anom)
            for lvl in (-2.0, -1.0, 1.5, 2.5, 3.5, 4.5, 5.5):
                iso = np.maximum(iso, np.clip(1.0 - np.abs(anom - lvl) / 0.095, 0.0, 1.0))
            iso_col = np.where((anom >= 0)[..., None], A(255, 224, 158), A(168, 218, 255))
            sea = sea + iso[..., None] * trop_m * iso_col * 0.22 * sst_op

            surf = sea * lamb * (1.0 - ld) + gnd * ld
            # Signature california-twin glowing champagne-gold coastlines!
            if gold_coast > 0.01:
                surf *= (1.0 - np.clip(cg * 0.42, 0.0, 0.36) * gold_coast)
                surf += cg * A(*COPPER_GLOW) * 0.90 * gold_coast
                ek = ce * gold_coast * 0.85
                surf = surf * (1.0 - ek) + A(*COPPER_CORE) * ek

            # Warm amber NASA Black Marble city lights!
            bl = cv2.GaussianBlur(lt, (0, 0), 3.0)[..., None]
            surf += (lt[..., None] * A(255, 206, 128) * 1.18 + bl * A(196, 114, 52) * 0.88) * ld

            vis = np.clip(-(d0.astype(f32) * P0 + d1.astype(f32) * P1 + d2.astype(f32) * P2), 0.03, 1.0)
            am = (1.0 - np.exp(-0.044 / np.maximum(vis, 0.045)))[..., None]
            surf = surf * (1.0 - am * 0.72) + A(92, 98, 178) * (am * 0.72)
            aa = np.clip((1.0 - per.astype(f32)) * f / nr.astype(f32) / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0)[..., None] * (b < 0.0)[..., None]
            out = surf * aa + sky * (1.0 - aa)

        # Gentle california-twin highlight bloom + filmic tone curve + subtle grain
        hi = np.clip(out - 188.0, 0.0, None)
        out = out + cv2.GaussianBlur(hi, (0, 0), 8.0) * 0.46
        out = 255.0 * (1.0 - np.exp(-np.clip(out, 0.0, None) / 255.0 * 1.38)) / (1.0 - math.exp(-1.38)) * 0.98
        return np.clip(out + self.grain, 0.0, 255.0).astype(f32)

    def draw_winds_2x(self, im, cam, t, direction=-1.0, strength=1.0, alpha=0.85, lon0=-178.0, lon1=-84.0):
        """2x-supersampled glowing wind streamlines (juicy, luminous, california-twin style!)."""
        if alpha <= 0.02 or abs(strength) <= 0.03:
            return
        col = COLD if direction < 0 else GOLD
        if -0.8 < direction < 0.8:
            w_m = (direction + 1.0) * 0.5
            col = tuple(int(COLD[i] * (1.0 - w_m) + GOLD[i] * w_m) for i in range(3))
        segs = []
        span = lon1 - lon0
        for g in self.gusts:
            la0 = -16.0 + 32.0 * g[0]
            u = (g[1] + direction * t * (0.11 + 0.08 * g[2]) * max(0.3, abs(strength))) % 1.0
            tlen = 0.14 + 0.10 * g[3]
            pts, als = [], []
            for q in np.linspace(max(0.0, u - tlen) if direction > 0 else u,
                                 u if direction > 0 else min(1.0, u + tlen), 14):
                lo = lon0 + span * q
                la = la0 * (0.88 + 0.12 * math.cos(q * math.pi)) + 0.8 * math.sin(t * 1.1 + g[4] * 6.28 + q * 5.0)
                x, y, vis = project_vec(cam, ll_to_vec(la, lo)[None, :])
                if not vis[0]:
                    continue
                pts.append((float(x[0]), float(y[0])))
                rel = (q - (u - tlen)) / tlen if direction > 0 else ((u + tlen) - q) / tlen
                als.append(max(0.0, min(1.0, rel)) * (math.sin(math.pi * u) ** 0.55) * 0.90 * alpha)
            if len(pts) >= 2:
                segs.append((pts, als, 2.2 + 1.6 * g[5], col))
        strokes_2x(im, segs, blur=4.2, gain=0.95)

    def draw_teleconnections_2x(self, im, cam, t, alpha=1.0):
        if alpha <= 0.02:
            return
        segs = []
        for arcs, col_base, col_hi in [(self.rain_arcs, COLD, (226, 244, 255)), (self.dry_arcs, COPPER_GLOW, (255, 236, 190))]:
            for idx, vecs in enumerate(arcs):
                sx, sy, sv = project_vec(cam, vecs)
                if np.sum(sv) < 5:
                    continue
                pts = list(zip(sx[sv].tolist(), sy[sv].tolist()))
                segs.append((pts, [0.46 * alpha] * len(pts), 4.0, col_base))
                # Moving glowing packet
                u = (t * 0.34 + idx * 0.28) % 1.0
                i1 = max(2, int(u * (len(vecs) - 1)))
                i0 = max(0, i1 - 26)
                psx, psy, psv = project_vec(cam, vecs[i0:i1 + 1])
                if np.sum(psv) >= 2:
                    ppts = list(zip(psx[psv].tolist(), psy[psv].tolist()))
                    lf = math.sin(math.pi * u) ** 0.5
                    pals = [(k / max(1, len(ppts) - 1)) ** 1.4 * lf * alpha for k in range(len(ppts))]
                    segs.append((ppts, pals, 6.2, col_hi))
        strokes_2x(im, segs, blur=5.5, gain=1.05)

    def draw_equator_2x(self, im, cam, alpha=0.42):
        px, py, vis = project_vec(cam, self.eq_vecs)
        segs = []
        for i in range(0, len(px) - 1, 2):
            if i % 6 >= 4:
                continue
            if vis[i] and vis[i + 1] and -60 <= px[i] <= W + 60 and 120 <= py[i] <= H - 120:
                segs.append(([(float(px[i]), float(py[i])), (float(px[i + 1]), float(py[i + 1]))],
                             [alpha, alpha], 1.8, COPPER_CORE))
        strokes_2x(im, segs, blur=2.2, gain=0.80)

    def draw_thermal_bar(self, im, y0, a=1.0):
        """BOLD mobile-readable thermal legend bar (-4°C [blue->indigo->copper->gold] +6°C)."""
        bw, bh = 380, 14
        bx0 = W // 2 - bw // 2
        xs_b = np.linspace(-4.0, 6.0, bw, dtype=f32)[None, :].repeat(bh, axis=0)
        brgb, ba_ = ssta_to_overlay_rgb(xs_b)
        base_c = A(24, 30, 64)
        comp = base_c[None, None, :] * (1.0 - ba_[..., None]) + brgb * ba_[..., None]
        msk_im = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(msk_im).rounded_rectangle([0, 0, bw, bh], 7, fill=255)
        mk = (np.asarray(msk_im).astype(f32) / 255.0)[..., None] * a
        reg = im[y0:y0 + bh, bx0:bx0 + bw]
        reg[:] = reg * (1.0 - mk) + comp * mk
        text_halo(im, (bx0 - 18, y0 + bh // 2), "−4°C", 30, COLD, a, "rm", sh=0.95)
        text_halo(im, (bx0 + bw + 18, y0 + bh // 2), "+6°C", 30, GOLD, a, "lm", sh=0.95)
        text_halo(im, (W // 2, y0 + bh + 28), "Sea temperature vs normal", 26, STONE, a * 0.96, "mm", sh=0.92)

    def render_split_act(self, t):
        """Signature california-twin SIDE-BY-SIDE SPLIT-SCREEN: Dec 2021 Normal | Dec 2026 El Nino!"""
        u = ease5((t - 4.30) / 7.30)
        # Centered cleanly over Pacific facing Peru/Americas — lifted cleanly for spacious split labels!
        cam_p = make_cam(1.5, -124.0 + 4.0 * u, 2.50, 38.0, 880.0)
        im_l = self.render_earth(t, cam_p, morph_u=0.0, sst_op=1.0, gold_coast=0.72)
        self.draw_equator_2x(im_l, cam_p, alpha=0.45)
        self.draw_winds_2x(im_l, cam_p, t, direction=-1.0, strength=1.15, alpha=0.92)

        im_r = self.render_earth(t, cam_p, morph_u=1.0, sst_op=1.0, gold_coast=0.72)
        self.draw_equator_2x(im_r, cam_p, alpha=0.45)
        self.draw_winds_2x(im_r, cam_p, t, direction=+1.0, strength=0.95, alpha=0.90)

        # Combine cleanly at x = 540 with crisp subtle plum bevel hairline!
        im = np.concatenate([im_l[:, :W // 2], im_r[:, W // 2:]], axis=1)
        x_mid = W // 2
        im[:, x_mid - 14:x_mid + 14] *= (1.0 - 0.55 * np.exp(-((np.arange(-14, 14, dtype=f32) / 5.5) ** 2))[None, :, None])
        im[:, x_mid - 2:x_mid + 2] = A(14, 11, 24)

        # Massive mobile-readable two-tone headers + side labels!
        a_in = ease5((t - 4.45) / 0.45)
        text_halo(im, (W // 2, 260), "Compare five years.", 82, PAPER, a_in, face=GLOOCK, sh=0.95)
        text_halo(im, (W // 2, 344), "Same ocean, two worlds.", 36, STONE, a_in, sh=0.95)

        text_halo(im, (W // 4, 1296), "Dec 2021", 54, COLD, a_in, face=GLOOCK, sh=1.0)
        text_halo(im, (W // 4, 1352), "←  Normal trades", 32, COLD, a_in, sh=1.0)
        text_halo(im, (W * 3 // 4, 1296), "Dec 2026", 54, GOLD, a_in, face=GLOOCK, sh=1.0)
        text_halo(im, (W * 3 // 4, 1352), "Warmth floods east  →", 32, GOLD, a_in, sh=1.0)

        # Bold scale bar centered cleanly below labels in pure plum space!
        self.draw_thermal_bar(im, 1408, a=a_in)
        return im

    def render_globe_scene(self, t, is_cover=False):
        if not is_cover and 4.30 <= t < 11.60:
            im = self.render_split_act(t)
        elif is_cover or t < 4.30:
            u = 0.0 if is_cover else ease5(t / 4.30)
            cam = make_cam(1.5, -124.0 + 4.0 * u, 2.34, 37.0, 1082.0 - 8.0 * u)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0, gold_coast=0.76)
            self.draw_equator_2x(im, cam, alpha=0.40)
            self.draw_winds_2x(im, cam, t, direction=+1.0, strength=0.65, alpha=0.58)
            ha = 1.0 if is_cover else (1.0 - ease5((t - 3.85) / 0.40))
            # california-twin two-tone magazine cover — safe inside 9:16 AND 4:5 Feed crop!
            text_halo(im, (W // 2, 248), "NOAA  ·  DECEMBER 2026", 30, GOLD, ha, sh=0.95)
            text_halo(im, (W // 2, 344), "Right now, this sea", 94, COLD, ha, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 444), "is up to 6°C too warm.", 88, PAPER, ha, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 524), "And it's reshaping Earth's weather.", 36, GOLD, ha, sh=0.98)
            self.draw_thermal_bar(im, 1564, a=ha)
        elif t < 17.10:
            # Act 2b: Full-frame live slosh morph (Dec 2021 -> Dec 2026!)
            morph_u = ease5((t - 12.10) / 3.80)
            w_dir = -1.0 + 2.0 * ease5((t - 11.95) / 3.00)
            cam = make_cam(0.0, -138.0 + 10.0 * ease5((t - 11.60) / 5.50), 2.52, 38.5, 845.0)
            im = self.render_earth(t, cam, morph_u=morph_u, sst_op=1.0, gold_coast=0.72)
            self.draw_equator_2x(im, cam, alpha=0.40)
            self.draw_winds_2x(im, cam, t, direction=w_dir, strength=0.90, alpha=0.88)
            ta = ease5((t - 11.80) / 0.40)
            text_halo(im, (W // 2, 250), "DEC 2021  →  DEC 2026", 28, STONE, ta, sh=0.95)
            text_halo(im, (W // 2, 338), "The great slosh.", 92, PAPER, ta, face=GLOOCK, sh=0.98)
            val = -1.04 * (1.0 - morph_u) + 3.66 * morph_u
            col = COLD if val < 0 else GOLD
            text_halo(im, (W // 2, 1344), f"{val:+.1f}°C", 74, col, ta, sh=1.0)
            lbl = "Dec 2021 cool baseline" if morph_u < 0.30 else ("Dec 2026 El Niño peak" if morph_u > 0.78 else "Warmth sloshing east →")
            text_halo(im, (W // 2, 1412), f"Niño-3.4  ·  {lbl}", 30, STONE, ta, sh=0.95)
        elif t < 25.60:
            # Act 3: Macro close-up Peru / Ecuador / Galápagos (Niño-1+2, +6.0°C!)
            u = ease5((t - 17.10) / 8.50)
            cam = make_cam(-5.5, -84.0 + 2.5 * u, 1.66 - 0.05 * u, 36.0, 1020.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0, gold_coast=0.88)
            self.draw_equator_2x(im, cam, alpha=0.45)
            self.draw_winds_2x(im, cam, t, direction=+1.0, strength=0.50, alpha=0.45)
            # Glowing Niño-1+2 box (2x strokes!)
            px, py, vis = project_vec(cam, self.nino12_box)
            if np.sum(vis) >= 3:
                bpts = list(zip(px[vis].tolist(), py[vis].tolist()))
                strokes_2x(im, [(bpts, [0.95] * len(bpts), 4.5, COPPER_CORE)], blur=7.0, gain=1.0)
            na = ease5(min(1.0, (t - 17.30) / 0.45, (25.45 - t) / 0.35))
            text_halo(im, (W // 2, 248), "PERUVIAN FISHERMEN NAMED IT", 28, GOLD, na, sh=0.98)
            text_halo(im, (W // 2, 340), "El Niño.", 104, GOLD, na, face=GLOOCK, sh=1.0)
            # Mobile-legible map labels (36-42px bold + glowing dots!)
            bx, by, bvis = project_vec(cam, ll_to_vec(-7.5, -90.0)[None, :])
            if bvis[0]:
                x, y = float(bx[0]), float(by[0])
                text_halo(im, (x - 28, y + 62), "Niño-1+2  ·  Off Peru", 36, PAPER, na, "rm", sh=1.0)
                text_halo(im, (x - 28, y + 108), "+6.0°C above normal", 38, GOLD, na, "rm", sh=1.0)
            for glt, glo, gtxt, side in [(-12.2, -73.0, "Peru", "l"), (-1.5, -77.6, "Ecuador", "l"), (2.6, -91.5, "Galápagos", "m")]:
                gx, gy, gvis = project_vec(cam, ll_to_vec(glt, glo)[None, :])
                if gvis[0]:
                    if side != "m":
                        dot_glow(im, float(gx[0]), float(gy[0]), 7, COPPER_CORE, na)
                    text_halo(im, (float(gx[0]) + (18 if side == "l" else 0), float(gy[0])), gtxt, 36, PAPER, na, side, sh=1.0)
        elif t < 36.10:
            # Act 4: Full-Pacific teleconnection ripples (Indo/Aus left + Americas right!)
            u = ease5((t - 25.60) / 10.50)
            cam = make_cam(2.0, -172.0 + 18.0 * u, 2.94, 41.0, 920.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=0.92, gold_coast=0.72)
            self.draw_equator_2x(im, cam, alpha=0.40)
            ta = ease5(min(1.0, (t - 25.85) / 0.50, (35.90 - t) / 0.40))
            self.draw_teleconnections_2x(im, cam, t, alpha=ta)
            text_halo(im, (W // 2, 248), "GLOBAL WEATHER RIPPLE", 28, STONE, ta, sh=0.95)
            text_halo(im, (W // 2, 338), "One warm engine.", 92, PAPER, ta, face=GLOOCK, sh=0.98)
            for rlt, rlo, rtxt, rsub, rcol in [
                (-16.0, 145.0, "Indonesia & Aus", "Hotter & drier", WARM),
                (26.0, -104.0, "Americas", "Heavier rains", COLD),
            ]:
                rx, ry, rvis = project_vec(cam, ll_to_vec(rlt, rlo)[None, :])
                if rvis[0]:
                    text_halo(im, (float(rx[0]), float(ry[0]) - 22), rtxt, 38, PAPER, ta, sh=1.0)
                    text_halo(im, (float(rx[0]), float(ry[0]) + 22), rsub, 34, rcol, ta, sh=1.0)
        else:
            # Act 5: Historic 4-bar comparison (mobile-bold 34-40px labels!)
            u = ease5((t - 36.10) / 1.80)
            cam = make_cam(1.5, -138.0 + 10.0 * u, 2.66, 38.5, 785.0)
            im = self.render_earth(t, cam, morph_u=1.0, sst_op=1.0, gold_coast=0.72)
            self.draw_equator_2x(im, cam, alpha=0.40)
            self.draw_winds_2x(im, cam, t, direction=+1.0, strength=0.45, alpha=0.38)
            ba = ease5((t - 36.30) / 0.45)
            text_halo(im, (W // 2, 248), "NOAA WEEKLY NIÑO-3.4 PEAK", 28, STONE, ba, sh=0.95)
            text_halo(im, (W // 2, 336), "Since 1981.", 94, GOLD, ba, face=GLOOCK, sh=1.0)
            text_halo(im, (W // 2, 1244), "1991–2020 baseline", 28, STONE, ba, sh=0.92)
            items = [("1982", 2.6, STONE), ("1997", 2.3, STONE), ("2015", 3.0, WARM), ("2026", 3.6, GOLD)]
            y_base, max_h = 1408, 92.0
            xs = [W // 2 - 275, W // 2 - 92, W // 2 + 92, W // 2 + 275]
            im[y_base - 1:y_base + 2, xs[0] - 68:xs[-1] + 68] = im[y_base - 1:y_base + 2, xs[0] - 68:xs[-1] + 68] * 0.5 + A(180, 175, 198) * 0.5
            for i, ((yr, val, col), x) in enumerate(zip(items, xs)):
                grow = ease_out3((t - 36.30 - i * 0.18) / 0.85)
                bh = max(4, int(round(max_h * (val / 3.6) * grow)))
                bw = 66
                # Smooth anti-aliased glowing rounded bar
                bm = Image.new("L", (bw, bh), 0)
                ImageDraw.Draw(bm).rounded_rectangle([0, 0, bw - 1, bh - 1], 10, fill=255)
                m_a = (np.asarray(bm).astype(f32) / 255.0)[..., None] * (0.92 if yr == "2026" else 0.65) * ba
                reg = im[y_base - bh:y_base, x - bw // 2:x + bw // 2]
                reg[:] = reg * (1.0 - m_a) + A(*col) * m_a
                text_halo(im, (x, y_base - bh - 30), f"+{val:.1f}°C", 36 if yr == "2026" else 30, col, ba * min(1.0, grow * 1.4), sh=0.98)
                text_halo(im, (x, y_base + 30), yr, 30, PAPER if yr == "2026" else STONE, ba, sh=0.95)

        # Captions (california-twin 48px bold, auto-fit to 900px width!)
        if not is_cover:
            for a_c, b_c, txt in CAPTIONS:
                if a_c <= t <= b_c:
                    al = ease5(min(1.0, (t - a_c) / 0.22, (b_c - t) / 0.22))
                    f_sz = int(min(48, 48 * 910 / max(1.0, font(INTER_B, 48).getlength(txt))))
                    text_halo(im, (W // 2, 1516), txt, f_sz, PAPER, al, sh=1.0)
                    break

        # Consistent clean brand mark — NEVER collides with thermal bar on cover or hook!
        if is_cover or t < 4.30:
            text_halo(im, (W // 2, 1680), "warmsector.com", 34, PAPER, 0.96, sh=0.85)
            text_halo(im, (W // 2, 1732), "NOAA OISST v2.1 & CPC  ·  NASA Blue & Black Marble", 21, STONE, 0.72, sh=0.75)
        else:
            text_halo(im, (W // 2, 1606), "warmsector.com", 30, PAPER, 0.92, sh=0.80)
            text_halo(im, (W // 2, 1660), "NOAA OISST v2.1 & CPC  ·  NASA Blue & Black Marble", 21, STONE, 0.72, sh=0.75)

        # Silky dip-to-plum mask across chapter cuts
        if not is_cover:
            for ct, half_d in CHAPTER_DIPS:
                d = abs(t - ct)
                if d < half_d:
                    blk = 1.0 - ease5(d / half_d)
                    im = im * (1.0 - blk) + A(*BG_INK) * blk
        return np.clip(im, 0.0, 255.0).astype(np.uint8)

    def render_close(self, t):
        assert self.print_close_src is not None
        lt = max(0.0, t - XF_START)
        a = ease5(lt / 0.85)
        frame = Image.new("RGBA", (W, H), BG_INK + (255,))
        ux, uy = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4))
        aura = np.exp(-(((ux) / 1.15) ** 2 + ((uy + 0.02) / 0.72) ** 2))
        ar = np.zeros((H // 4, W // 4, 4), dtype=np.uint8)
        ar[..., 0], ar[..., 1], ar[..., 2] = 158, 102, 114
        ar[..., 3] = np.clip(aura * 28.0 * a, 0, 255).astype(np.uint8)
        frame.alpha_composite(Image.fromarray(ar).resize((W, H), Image.BILINEAR))

        im = np.asarray(frame.convert("RGB"), dtype=f32)
        text_halo(im, (W // 2, 248), "Every sunrise, storm and season of your town", 31, STONE, a, sh=0.4)
        text_halo(im, (W // 2, 344), "A year of skies.", 94, PAPER, a, face=GLOOCK, sh=0.5)
        frame = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA")

        pw = 870
        src = self.print_close_src
        z = 1.0 + 0.036 * ease5(lt / 7.8)
        sw, sh = src.size
        cw, ch = sw / z, sh / z
        framed = src.crop(((sw - cw) / 2, (sh - ch) / 2, (sw + cw) / 2, (sh + ch) / 2)).resize((pw, pw), Image.LANCZOS).convert("RGBA")
        px, py = (W - pw) // 2, 444
        sh_ov = Image.new("RGBA", (pw + 80, pw + 80), (0, 0, 0, 0))
        ImageDraw.Draw(sh_ov).rounded_rectangle([40, 56, pw + 40, pw + 56], 16, fill=(4, 4, 10, int(190 * a)))
        frame.alpha_composite(sh_ov.filter(ImageFilter.GaussianBlur(22)), (px - 40, py - 40))
        msk = Image.new("L", (pw, pw), 0)
        ImageDraw.Draw(msk).rounded_rectangle([0, 0, pw, pw], 14, fill=int(255 * a))
        frame.paste(framed, (px, py), msk)

        im2 = np.asarray(frame.convert("RGB"), dtype=f32)
        text_halo(im2, (W // 2, 1404), "Drawn from real weather data.", 38, STONE, a, sh=0.4)
        text_halo(im2, (W // 2, 1478), "warmsector.com", 48, GOLD, a, sh=0.5)
        frame = Image.fromarray(np.clip(im2, 0, 255).astype(np.uint8)).convert("RGBA")
        wmc = self.wm_lg.copy()
        wmc.putalpha(wmc.getchannel("A").point(lambda v: int(v * a)))
        frame.alpha_composite(wmc, (W // 2 - wmc.width // 2, 1554))
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        return self.render_close(t + 0.45)


def run_check_only():
    w = ElNinoWorldV4()
    out_cover = os.path.join(HERE, "cover-elnino-v4.jpg")
    out_feed = os.path.join(HERE, "cover-elnino-v4-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-elnino-v4.jpg")

    cov = Image.fromarray(w.render_globe_scene(0.0, is_cover=True))
    cov.save(out_cover, quality=94)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved v4 cover & 4:5 crop:", out_cover, flush=True)

    ts = [0.6, 8.0, 14.5, 20.4, 29.8, 39.2, 42.2, 43.90, 47.5]
    lbs = [
        "0.6s · Cover Hook",
        "8.0s · SPLIT Normal|ElNino",
        "14.5s · Slosh Morph",
        "20.4s · Peru +6.0°C",
        "29.8s · Global Ripples",
        "39.2s · 4-Bar Peak",
        "42.2s · Poetic Close",
        "43.90s · Dip-to-plum",
        "47.5s · A year of skies.",
    ]
    tw, th, pad = 340, 604, 14
    sheet = Image.new("RGB", (tw * 3 + pad * 4, th * 3 + pad * 4), BG_INK)
    dr = ImageDraw.Draw(sheet)
    lf = font(INTER_B, 19)
    for i, (ct, lb) in enumerate(zip(ts, lbs)):
        fr = Image.fromarray(w.render_frame(ct)).resize((tw, th), Image.LANCZOS)
        r, c = divmod(i, 3)
        x, y = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(fr, (x, y))
        dr.rounded_rectangle([x + 8, y + 8, x + 286, y + 36], 6, fill=(12, 10, 20))
        dr.text((x + 14, y + 11), lb, font=lf, fill=PAPER)
    sheet.save(out_sheet, quality=92)
    print("Saved v4 check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = ElNinoWorldV4()
    cmd = [
        ff, "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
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
