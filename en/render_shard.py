"""render_elnino.py: Flagship 5-act Warm Sector 3D perspective globe Reel:
"Right now, this sea is up to 6°C too warm." (December 2026 Super El Nino)

Real open datasets:
- NOAA NCEI OISST v2.1 0.5-deg global SST anomaly (2026-12-09 peak vs 2021-12-15 cool baseline!)
- NOAA CPC wksst9120.for (1991-2020 base) weekly Nino-3.4 peak comparison (1982, 1997, 2015, 2026)
- NASA Blue Marble & Black Marble 4K + ETOPO 2K relief

Visual style follows `.claude/skills/globe-reel-style/SKILL.md`:
- Obsidian-plum Earth (#120F1D) with deep indigo bathymetry & subtle warm amber city lights
- Smooth molten copper-gold (+6°C) vs glacial cobalt-ice (-3°C) OISST thermal palette (zero neon rainbow!)
- Silky continuous trade-wind streamlines that visibly SLOW, STALL, and REVERSE EASTWARD as ocean morphs!
- 5 distinct global chapters with zero dizzying whip-pans (dip-to-plum cuts):
  Act 1 (0.00-4.40s):  Full blazing Equatorial Pacific hook (Dec 2026 live OISST peak!)
  Act 2 (4.40-15.60s): Normal/Cool Dec 2021 (brisk west trades) -> LIVE MORPH -> Dec 2026 El Nino slosh!
  Act 3 (15.60-24.20s): Macro close-up off Peru, Ecuador & Galapagos (Niño-1+2 box, +6.0°C / Christmas origin!)
  Act 4 (24.20-35.80s): Global teleconnection ripples — heavier rain arcs (Americas) vs drier heat (Indonesia/Aus)
  Act 5 (35.80-43.20s): Full Pacific lifted mandala + minimal 4-bar historical peak comparison (1982/1997/2015/2026)
  Act 6 (43.20-50.50s): Clean dip-to-plum -> "A year of skies." gallery close

Dual mode:
  py render_elnino.py --check-only
  py render_elnino.py --part i n out_dir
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
GLOBE_DUR = 44.0
XF_START = 43.10
TOTAL_DUR = 51.00
N_GLOBE = int(round(GLOBE_DUR * FPS))
SUB = 16
SHIFT = 4

f32 = np.float32

BG_INK = (18, 15, 29)
PAPER = (246, 242, 235)
STONE = (206, 200, 214)
STONE_DIM = (146, 140, 162)
COPPER = (212, 118, 108)
COPPER_LIGHT = (240, 184, 146)
GOLD = (248, 214, 148)
AMBER = (246, 166, 86)
ICE = (142, 204, 255)
ICE_CORE = (214, 236, 255)

CHAPTER_DIPS = [
    (4.35, 0.28),    # Act 1 -> Act 2 (Cool baseline -> live slosh morph!)
    (15.65, 0.28),   # Act 2 -> Act 3 (Macro Peru / Ecuador / Nino-1+2!)
    (24.30, 0.28),   # Act 3 -> Act 4 (Global teleconnection ripples!)
]


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ease_out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def cam_at(t):
    if t < 4.35:
        # Act 1 Hook: dramatic Equatorial Pacific showing FULL molten amber tongue slamming Peru!
        u = ease5(t / 4.35)
        return (1.5, -124.0 + 4.0 * u, 2.24, 36.0, 1085.0 - 12.0 * u)
    elif t < 15.65:
        # Act 2 Morph: lifted cleanly above -1.0C / +1.7C / +3.7C so ZERO rim overlap!
        u = ease5((t - 4.35) / 11.30)
        return (0.0, -138.0 + 8.0 * u, 2.48, 38.0, 825.0)
    elif t < 24.30:
        # Act 3 Macro Peru, Ecuador, Galapagos & Nino-1+2 (+6.0C!)
        u = ease5((t - 15.65) / 8.65)
        return (-5.5, -84.0 + 2.5 * u, 1.62 - 0.05 * u, 35.5, 1005.0)
    elif t < 35.80:
        # Act 4 Global weather shuffle: pan smoothly across full Pacific so BOTH Indo/Aus left AND Americas right blaze!
        u = ease5((t - 24.30) / 11.50)
        return (2.0, -172.0 + 18.0 * u, 2.94, 41.0, 915.0)
    else:
        # Act 5 Historic comparison: pulled out & lifted cleanly -> pure plum space for 4-bar chart!
        u = ease5((t - 35.80) / 2.20)
        u2 = ease5((t - 38.00) / 6.00) if t > 38.00 else 0.0
        la = 2.0 * (1.0 - u) + 1.5 * u
        lo = (-148.0 * (1.0 - u) + (-128.0) * u) + 4.0 * u2
        dist = 2.86 * (1.0 - u) + 2.66 * u
        fov = 40.5 * (1.0 - u) + 38.5 * u
        scy = 920.0 * (1.0 - u) + 790.0 * u
        return (la, lo, dist, fov, scy)


# Placeholder captions — will be snapped millisecond-accurately to Sulafat take1.wav once recorded!
CAPTIONS = [
    (4.65, 10.60, [[("Normally, steady ", PAPER), ("trade winds", ICE)], [("push warm water west.", PAPER)]]),
    (10.80, 15.40, [[("When they weaken, ", PAPER), ("all that warmth", GOLD)], [("sloshes 8,000 miles east.", PAPER)]]),

    (15.95, 20.60, [[("Peruvian fishermen noticed it", PAPER)], [("arriving around ", PAPER), ("Christmas.", GOLD)]]),
    (20.80, 24.05, [[("They named it ", PAPER), ("El Niño —", COPPER_LIGHT)], [("the Christ Child.", PAPER)]]),

    (24.65, 29.60, [[("It doesn't stay in the ocean.", PAPER)], [("It shifts ", PAPER), ("rain and storm tracks.", GOLD)]]),
    (29.85, 35.50, [[("Heavier rains toward ", PAPER), ("the Americas.", ICE)], [("Drier heat across ", PAPER), ("Asia & Australia.", COPPER_LIGHT)]]),

    (36.15, 40.30, [[("Highest weekly reading", GOLD)], [("in NOAA's file since 1981.", PAPER)]]),
    (40.50, 43.30, [[("Send this to someone wondering", PAPER)], [("why the weather feels unusual.", COPPER_LIGHT)]]),
]


def ll_to_vec(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * np.sin(lo), math.sin(la)], dtype=np.float64)


def make_cam(center_lat, center_lon, dist, fov=36.0, screen_cy=1010.0):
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
    vis = (z > 0.0) & (((c[None, :] - vecs) * vecs).sum(axis=1) > 0.025)
    z_safe = np.where(z > 1e-4, z, 1.0)
    x = W / 2.0 + f * (q @ R) / z_safe
    y = cy - f * (q @ U) / z_safe
    return x, y, vis


def font(path, size, _c={}):
    k = (path, int(round(size)))
    if k not in _c:
        _c[k] = ImageFont.truetype(path, k[1])
    return _c[k]


def draw_text_soft(ov, xy, text, fnt, fill, anchor="mm", shadow_alpha=205, dy=3, blur=7):
    ia = fill[3] if len(fill) == 4 else 255
    if ia <= 2:
        return
    x, y = xy
    tw = int(ImageDraw.Draw(ov).textlength(text, font=fnt)) + 72
    th = int(fnt.size * 1.95) + 46
    st = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ax = {"mm": tw // 2, "lm": 36, "rm": tw - 36}[anchor]
    ay = th // 2
    if shadow_alpha > 0:
        ImageDraw.Draw(st).text((ax, ay + dy), text, font=fnt,
                                fill=(6, 4, 14, int(shadow_alpha * (ia / 255.0))), anchor=anchor)
        st = st.filter(ImageFilter.GaussianBlur(blur))
    ImageDraw.Draw(st).text((ax, ay), text, font=fnt, fill=fill, anchor=anchor)
    ov.alpha_composite(st, (int(round(x - ax)), int(round(y - ay))))


def draw_rich_line(ov, cx, cy, spans, fnt, alpha=1.0, shadow_alpha=235):
    ia = int(255 * alpha)
    if ia <= 2:
        return
    d0 = ImageDraw.Draw(ov)
    widths = [d0.textlength(txt, font=fnt) for txt, _ in spans]
    total_w = sum(widths)
    tw = int(total_w) + 74
    th = int(fnt.size * 1.95) + 46
    st = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(st)
    ay = th // 2
    x0 = (tw - total_w) / 2.0
    if shadow_alpha > 0:
        cur = x0
        for (txt, _), w in zip(spans, widths):
            sd.text((cur, ay + 3), txt, font=fnt, fill=(6, 4, 14, int(shadow_alpha * alpha)), anchor="lm")
            cur += w
        st = st.filter(ImageFilter.GaussianBlur(7))
        sd = ImageDraw.Draw(st)
    cur = x0
    for (txt, col), w in zip(spans, widths):
        sd.text((cur, ay), txt, font=fnt, fill=col + (ia,), anchor="lm")
        cur += w
    ov.alpha_composite(st, (int(round(cx - tw / 2.0)), int(round(cy - ay))))


def ssta_to_overlay_rgb(anom):
    """Editorial luxury molten-amber & glacial-cobalt thermal colourway (ZERO pale beige washout!):
       Negative (-4..0°C): deep sapphire -> luminous glacial cobalt-ice
       Zero (0°C):         transparent (obsidian-indigo ocean shows through!)
       Positive (0..+6°C): deep terracotta-crimson -> burnished copper -> molten amber -> warm gold peak!
    """
    a = np.clip(anom, -5.5, 6.8)
    w = np.clip((a - 0.45) / 5.80, 0.0, 1.0)
    w_s = w ** 0.85
    # Deep crimson-copper -> saturated burnt orange -> rich molten gold (never flat cream!)
    r_w = np.clip(0.46 + 0.50 * (w_s ** 0.55), 0.0, 0.96)
    g_w = np.clip(0.11 + 0.46 * (w_s ** 1.15) + 0.16 * np.clip((w_s - 0.58) / 0.42, 0.0, 1.0), 0.0, 0.74)
    b_w = np.clip(0.08 + 0.08 * w_s + 0.24 * np.clip((w_s - 0.65) / 0.35, 0.0, 1.0), 0.0, 0.42)
    warm_rgb = np.stack([r_w, g_w, b_w], axis=-1)
    warm_a = np.clip((a - 0.45) / 4.40, 0.0, 1.0) ** 0.78 * 0.92

    c = np.clip((-a - 0.45) / 3.80, 0.0, 1.0)
    c_s = c ** 0.82
    r_c = np.clip(0.08 + 0.26 * (c_s ** 1.4), 0.0, 0.42)
    g_c = np.clip(0.28 + 0.42 * c_s, 0.0, 0.72)
    b_c = np.clip(0.62 + 0.36 * (c_s ** 0.7), 0.0, 0.98)
    cool_rgb = np.stack([r_c, g_c, b_c], axis=-1)
    cool_a = np.clip((-a - 0.45) / 3.20, 0.0, 1.0) ** 0.82 * 0.86

    ov_rgb = np.where((a >= 0)[..., None], warm_rgb, cool_rgb)
    ov_a = np.where(a >= 0, warm_a, cool_a)
    return ov_rgb.astype(f32), ov_a.astype(f32)


def make_great_arc(lat0, lon0, lat1, lon1, bend_lat=0.0, n=120):
    """Smooth elevated curved spline arc on unit sphere between two regions."""
    la0, lo0 = lat0, lon0
    la1, lo1 = lat1, lon1
    dlo = ((lo1 - lo0 + 180.0) % 360.0) - 180.0
    us = np.linspace(0.0, 1.0, n)
    lats = la0 + (la1 - la0) * us + bend_lat * np.sin(np.pi * us)
    lons = lo0 + dlo * us
    la_r = np.radians(lats)
    lo_r = np.radians(lons)
    return np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1)


class ElNinoWorld:
    def __init__(self):
        self.facts = json.load(open(FACTS_PATH, encoding="utf-8"))
        tw, th = 4096, 2048
        self.day = np.asarray(Image.open(DAY_WORLD).convert("RGB").resize((tw, th), Image.LANCZOS), dtype=np.uint8)
        ngt = np.asarray(Image.open(NIGHT_WORLD).convert("RGB").resize((tw, th), Image.LANCZOS), dtype=f32)
        self.lights = np.clip((ngt.max(axis=-1) - 82.0) / 140.0, 0.0, 1.0) ** 1.18
        h_arr = np.load(H_WORLD)["h"].astype(f32)
        self.elev = cv2.resize(h_arr, (tw, th), interpolation=cv2.INTER_AREA)
        self.land = np.clip((self.elev + 10.0) / 30.0, 0.0, 1.0)
        coast_blur = cv2.GaussianBlur(self.land, (0, 0), 1.35)
        self.coast = np.clip((coast_blur - 0.14) * (1.0 - self.land) * 3.1, 0.0, 1.0)

        # Load REAL NOAA OISST v2.1 global 0.5-deg anomaly grids!
        # Source shape: (241, 720) spanning lat -60..+60, lon -180..+179.75
        ed = np.load(ENSO_PATH)
        def embed_global(arr):
            a = arr.astype(f32)
            a = np.where(a > -40.0, a, 0.0)
            # Smooth tiny coastal gaps cleanly before upsampling onto full equirectangular world map
            a = cv2.GaussianBlur(a, (0, 0), 1.2)
            full = np.zeros((1024, 2048), dtype=f32)
            # Flip vertically because OISST lat runs -60 -> +60 (south -> north), equirect runs +90 -> -90!
            a_flip = a[::-1, :]
            y0 = int(round((90.0 - 60.0) / 180.0 * 1024))
            y1 = int(round((90.0 - (-60.0)) / 180.0 * 1024))
            full[y0:y1, :] = cv2.resize(a_flip, (2048, y1 - y0), interpolation=cv2.INTER_CUBIC)
            return full

        self.anom_now = embed_global(ed["anom_now"])
        self.anom_cool = embed_global(ed["anom_cool"])

        # Seeded silky equatorial wind streamlines (multiple latitude lanes!)
        rng = np.random.default_rng(2026)
        self.wind_lanes = []
        for _ in range(135):
            self.wind_lanes.append((
                float(rng.uniform(-16.0, 16.0)),     # base lat
                float(rng.uniform(0.0, 1.0)),        # longitude phase inside Pacific (-178..-82)
                float(rng.uniform(0.075, 0.145)),    # speed
                float(rng.uniform(0.11, 0.21)),      # tail length fraction of basin
                float(rng.uniform(0.65, 1.05)),      # brightness
                float(rng.uniform(0.0, 6.28)),       # subtle vertical wave phase
            ))

        # Precompute teleconnection arcs (Global ripple from Equatorial Pacific!)
        self.rain_arcs = [
            make_great_arc(2.0, -135.0, -8.0, -79.0, bend_lat=-4.5),    # -> Peru/Ecuador heavy rain
            make_great_arc(4.0, -145.0, 29.0, -98.0, bend_lat=+11.0),   # -> Southern US storm track
            make_great_arc(5.0, -155.0, 35.0, -120.0, bend_lat=+9.0),   # -> California moisture
        ]
        self.dry_arcs = [
            make_great_arc(-1.0, 168.0, -4.0, 118.0, bend_lat=+3.0),     # -> Indonesia suppressed rain
            make_great_arc(-3.0, 174.0, -25.0, 147.0, bend_lat=-5.5),   # -> Eastern Australia heat/dry
        ]

        # Equator & Nino-1+2 box vectors
        lons = np.linspace(-180.0, 180.0, 720)
        lo_r = np.radians(lons)
        self.eq_lons = lons
        self.eq_vecs = np.stack([np.cos(lo_r), np.sin(lo_r), np.zeros_like(lo_r)], axis=-1)
        # Nino-1+2 outline: (0 to -10 lat, -90 to -80 lon)
        box_ll = [(0.0, -90.0), (0.0, -80.0), (-10.0, -80.0), (-10.0, -90.0), (0.0, -90.0)]
        bpts = []
        for i in range(len(box_ll) - 1):
            for u in np.linspace(0, 1, 20, endpoint=False):
                bpts.append(ll_to_vec(box_ll[i][0] + (box_ll[i + 1][0] - box_ll[i][0]) * u,
                                      box_ll[i][1] + (box_ll[i + 1][1] - box_ll[i][1]) * u))
        bpts.append(ll_to_vec(*box_ll[0]))
        self.nino12_box = np.array(bpts)

        # Subtle stars & grain
        g = np.random.default_rng(1997)
        sv = g.normal(size=(5200, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.pareto(2.4, 5200) * 0.14 + 0.04
        self.grain = (np.random.default_rng(2026).standard_normal((H, W)).astype(f32) * 0.0075)[..., None]

        wm = Image.open(WORDMARK).convert("RGBA")
        self.wm_sm = wm.resize((126, int(round(wm.height * 126 / wm.width))), Image.LANCZOS)
        self.wm_lg = wm.resize((210, int(round(wm.height * 210 / wm.width))), Image.LANCZOS)
        self.print_close_src = Image.open(PRINT_CLOSE_PATH).convert("RGB") if PRINT_CLOSE_PATH else None

        yy = np.arange(H, dtype=f32)
        top_a = np.clip((460.0 - yy) / 260.0, 0.0, 1.0) ** 1.3 * 150.0
        bot_a = np.clip((yy - 1400.0) / 300.0, 0.0, 1.0) ** 1.3 * 175.0
        sc = np.zeros((H, W, 4), dtype=np.uint8)
        sc[..., 0], sc[..., 1], sc[..., 2] = BG_INK
        sc[..., 3] = np.maximum(top_a, bot_a).astype(np.uint8)[:, None]
        self.scrim = Image.fromarray(sc)

    def render_globe(self, t, cam, morph_u=1.0, sst_opacity=1.0):
        """morph_u=0 -> real Dec 2021 cool baseline; morph_u=1 -> real Dec 2026 Super El Nino!"""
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

        yy = np.linspace(0.0, 1.0, H, dtype=f32)[:, None]
        sky = (np.array((0.044, 0.036, 0.080), f32) * (1.0 - yy)[..., None]
               + np.array((0.072, 0.058, 0.125), f32) * yy[..., None]) * np.ones((H, W, 1), f32)
        lim = np.where(b < 0.0, per - 1.0, math.sqrt(cc) - 1.0 + b * 0.6).astype(f32)
        air = np.exp(-np.maximum(lim, 0.0) / 0.010)[..., None]
        air_wide = np.exp(-np.maximum(lim, 0.0) / 0.048)[..., None]
        sky = (sky
               + air * np.array((0.40, 0.44, 0.80), f32) * 0.88
               + air_wide * np.array((0.18, 0.14, 0.32), f32) * 0.85)

        if not hit.all():
            z = self.stars_v @ F
            k = z > 0.2
            sx = W / 2.0 + f * (self.stars_v[k] @ R) / z[k]
            sy = cy - f * (self.stars_v[k] @ U) / z[k]
            m2 = self.stars_m[k] * (0.84 + 0.16 * np.sin(t * 2.1 + np.arange(k.sum())))
            ok = (sx > 2) & (sx < W - 3) & (sy > 2) & (sy < H - 3)
            st = np.zeros((H, W), f32)
            np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.2) * 1.9)
            st = cv2.GaussianBlur(st, (0, 0), 0.65)
            sky = sky + (st * (lim > 0.015))[..., None] * np.array((0.94, 0.91, 1.0), f32)

        out = sky
        if hit.any():
            tw, th = self.day.shape[1], self.day.shape[0]
            tx = (((lon + 180.0) / 360.0) * tw - 0.5).astype(f32)
            ty = (((90.0 - lat) / 180.0) * th - 0.5).astype(f32)
            dy = cv2.remap(self.day, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f32) / 255.0
            lt = cv2.remap(self.lights, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            ld = cv2.remap(self.land, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            cs = cv2.remap(self.coast, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            el = cv2.remap(self.elev, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            # Blend REAL OISST anomaly grids cleanly onto globe!
            atx = (((lon + 180.0) / 360.0) * 2048.0 - 0.5).astype(f32)
            aty = (((90.0 - lat) / 180.0) * 1024.0 - 0.5).astype(f32)
            a_now = cv2.remap(self.anom_now, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            a_cool = cv2.remap(self.anom_cool, atx, aty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            anom = a_cool * (1.0 - morph_u) + a_now * morph_u
            ov_rgb, ov_a = ssta_to_overlay_rgb(anom)

            # Soft gentle tropical focus mask (keeps the equatorial Pacific the unmistakable hero!)
            trop_m = np.exp(-((lat / 38.0) ** 4))[..., None]
            ov_a = (ov_a[..., None] * trop_m * sst_opacity)

            gx = cv2.Sobel(el, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(el, cv2.CV_32F, 0, 1, scale=0.125)
            sh = np.clip((gx * -0.56 + gy * -0.48) / 1600.0, -0.58, 0.68)[..., None]

            lum_d = dy.mean(axis=-1, keepdims=True)
            g_col = np.clip(lum_d * 0.42 + dy * 0.58, 0.0, 1.0) ** 0.92
            land_rgb = (g_col * np.array((0.26, 0.27, 0.42), f32) * 0.68
                        + np.array((0.032, 0.028, 0.060), f32)) * (1.0 + sh * 0.64)
            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea_rgb = (np.array((0.044, 0.064, 0.162), f32) * (1.0 - 0.44 * dep)
                       + np.array((0.020, 0.032, 0.098), f32) * (0.44 * dep))

            # Subtle glassy warm/cool sheen + delicate isotherm contour lines inside OISST sea!
            sea_rgb = sea_rgb * (1.0 - ov_a) + ov_rgb * ov_a
            # Subtle glowing contour rings at +1, +2, +3, +4, +5°C and -1, -2°C!
            iso = np.zeros_like(anom)
            for lvl in (-2.0, -1.0, 1.5, 2.5, 3.5, 4.5, 5.5):
                d_l = np.abs(anom - lvl)
                iso = np.maximum(iso, np.clip(1.0 - d_l / 0.095, 0.0, 1.0))
            iso_col = np.where((anom >= 0)[..., None],
                               np.array((1.0, 0.88, 0.62), f32),
                               np.array((0.66, 0.86, 1.0), f32))
            sea_rgb = sea_rgb + iso[..., None] * trop_m * iso_col * 0.24 * sst_opacity

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            gnd = gnd + cs * np.array((0.72, 0.70, 0.82), f32) * 0.36
            bl = cv2.GaussianBlur(lt, (0, 0), 2.6)[..., None]
            city_b = 0.98 if (15.5 <= t <= 24.3) else 0.78
            gnd = gnd + (lt[..., None] * np.array((1.28, 0.92, 0.48), f32)
                         + bl * np.array((0.52, 0.30, 0.12), f32)) * city_b * ld

            cv_ang = np.clip(-(d0.astype(f32) * P0 + d1.astype(f32) * P1 + d2.astype(f32) * P2), 0.02, 1.0)
            am = (1.0 - np.exp(-0.046 / np.maximum(cv_ang, 0.05)))[..., None]
            gnd = gnd * (1.0 - am * 0.70) + np.array((0.20, 0.24, 0.50), f32) * (am * 0.70)
            aa = np.clip((1.0 - per.astype(f32)) * f / nr.astype(f32) / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0)[..., None] * (b < 0.0)[..., None]
            out = gnd * aa + sky * (1.0 - aa)

        br = np.maximum(out - 0.70, 0.0)
        out = out + cv2.GaussianBlur(br, (0, 0), 5) * 0.30 + cv2.GaussianBlur(br, (0, 0), 22) * 0.20
        out = np.clip(1.0 - np.exp(-out * 1.48), 0.0, 1.0) ** (1.0 / 1.48)
        out = np.clip(out + self.grain, 0.0, 1.0)
        return (out * 255.0).astype(np.float32)

    def draw_trade_winds(self, img_f, cam, t, direction=-1.0, strength=1.0, alpha=0.85):
        """Silky curved equatorial wind streamlines!
           direction = -1.0 (brisk normal westward trades -> cobalt-ice)
           direction = +1.0 (weakened/reversing eastward burst -> warm champagne-gold!)
        """
        if alpha <= 0.02 or abs(strength) <= 0.03:
            return img_f
        buf = np.zeros((H, W), dtype=np.float32)
        head = np.zeros((H, W), dtype=np.float32)
        lon_min, lon_max = -178.0, -86.0
        span = lon_max - lon_min
        n_seg = 16

        for base_lat, ph, spd, tlen, br, wph in self.wind_lanes:
            u_head = (ph + direction * t * spd * max(0.25, abs(strength))) % 1.0
            # Soft fade at basin edges
            lf = math.sin(math.pi * u_head) ** 0.55
            if lf < 0.05:
                continue
            pts_v = []
            for j in range(n_seg):
                f_j = j / (n_seg - 1)  # 0=tail, 1=head
                u_cur = u_head - direction * tlen * (1.0 - f_j)
                if u_cur < 0.0 or u_cur > 1.0:
                    continue
                lo = lon_min + span * u_cur
                # Gentle undulating trade-wind convergence toward equator
                la = base_lat * (0.86 + 0.14 * math.cos(u_cur * math.pi)) + 0.8 * math.sin(t * 1.1 + wph + u_cur * 6.0)
                pts_v.append(ll_to_vec(la, lo))
            if len(pts_v) < 3:
                continue
            sx, sy, sv = project_vec(cam, np.array(pts_v))
            if not np.all(sv):
                continue
            n_p = len(sx)
            for j in range(n_p - 1):
                wf = (j + 1) / (n_p - 1)
                val = float(br * lf * (wf ** 1.7) * alpha * 0.82)
                p0 = (int(round(sx[j] * SUB)), int(round(sy[j] * SUB)))
                p1 = (int(round(sx[j + 1] * SUB)), int(round(sy[j + 1] * SUB)))
                cv2.line(buf, p0, p1, val, 2 if wf > 0.65 else 1, cv2.LINE_AA, shift=SHIFT)
            hx, hy = float(sx[-1]), float(sy[-1])
            if 2 <= hx < W - 2 and 2 <= hy < H - 2:
                cv2.circle(head, (int(round(hx * SUB)), int(round(hy * SUB))), 2 * SUB, float(br * lf * alpha * 0.9), -1, cv2.LINE_AA, shift=SHIFT)

        bg = cv2.GaussianBlur(buf, (0, 0), 2.2)
        hg = cv2.GaussianBlur(head, (0, 0), 3.6)
        # Smooth color transition: cobalt-ice (westward trades) <-> champagne-gold (eastward reversal!)
        warm_mix = np.clip((direction + 1.0) * 0.5, 0.0, 1.0)
        col_tail = np.array((128, 200, 255), f32) * (1.0 - warm_mix) + np.array((250, 206, 134), f32) * warm_mix
        col_head = np.array((222, 244, 255), f32) * (1.0 - warm_mix) + np.array((255, 238, 198), f32) * warm_mix
        img_f = img_f + (buf + bg * 0.65)[..., None] * col_tail * 0.66 + hg[..., None] * col_head * 0.72
        return np.clip(img_f, 0.0, 255.0)

    def draw_teleconnection_arcs(self, img_f, cam, t, alpha=1.0):
        """Flowing atmospheric ripple ribbons: heavy rain arcs (Americas) vs suppressed dry arcs (Indo/Aus)!"""
        if alpha <= 0.02:
            return img_f
        for arcs, col_t, col_h in [
            (self.rain_arcs, np.array((124, 202, 255), f32), np.array((228, 246, 255), f32)),
            (self.dry_arcs,  np.array((244, 158, 102), f32), np.array((255, 224, 172), f32)),
        ]:
            abuf = np.zeros((H, W), dtype=np.float32)
            pbuf = np.zeros((H, W), dtype=np.float32)
            for idx, vecs in enumerate(arcs):
                sx, sy, sv = project_vec(cam, vecs)
                if np.sum(sv) < 5:
                    continue
                pts = np.stack([np.round(sx[sv] * SUB), np.round(sy[sv] * SUB)], axis=1).astype(np.int32)
                cv2.polylines(abuf, [pts], False, alpha * 0.55, 4, cv2.LINE_AA, shift=SHIFT)
                # Animated glowing pulse packet cruising smoothly outward along arc!
                u = (t * 0.34 + idx * 0.27) % 1.0
                n_v = len(vecs)
                i1 = max(2, int(u * (n_v - 1)))
                i0 = max(0, i1 - 24)
                psx, psy, psv = project_vec(cam, vecs[i0:i1 + 1])
                if np.sum(psv) >= 2:
                    ppts = np.stack([np.round(psx[psv] * SUB), np.round(psy[psv] * SUB)], axis=1).astype(np.int32)
                    lf = math.sin(math.pi * u) ** 0.5
                    cv2.polylines(pbuf, [ppts], False, alpha * lf * 1.15, 5, cv2.LINE_AA, shift=SHIFT)
            ag = cv2.GaussianBlur(abuf, (0, 0), 4.5)
            pg = cv2.GaussianBlur(pbuf, (0, 0), 3.2)
            img_f = img_f + (abuf + ag * 0.6)[..., None] * col_t * 0.72 + (pbuf + pg * 0.8)[..., None] * col_h * 0.90
        return np.clip(img_f, 0.0, 255.0)

    def draw_equator_line(self, img_f, cam, alpha=0.40):
        px, py, vis = project_vec(cam, self.eq_vecs)
        gl = np.zeros((H, W), dtype=np.float32)
        for i in range(0, len(px) - 1, 2):
            if i % 6 >= 4:
                continue
            if vis[i] and vis[i + 1] and -60 <= px[i] <= W + 60 and 120 <= py[i] <= H - 120:
                cv2.line(gl, (int(round(px[i] * SUB)), int(round(py[i] * SUB))),
                         (int(round(px[i + 1] * SUB)), int(round(py[i + 1] * SUB))),
                         alpha * 0.70, 1, cv2.LINE_AA, shift=SHIFT)
        return np.clip(img_f + gl[..., None] * np.array((246, 212, 152), f32), 0.0, 255.0)

    def draw_nino12_box(self, img_f, ov, cam, t, alpha=1.0):
        px, py, vis = project_vec(cam, self.nino12_box)
        if np.sum(vis) >= 3:
            pts = np.stack([np.round(px[vis] * SUB), np.round(py[vis] * SUB)], axis=1).astype(np.int32)
            glow = np.zeros((H, W), dtype=np.float32)
            core = np.zeros((H, W), dtype=np.float32)
            cv2.polylines(glow, [pts], False, alpha, 10, cv2.LINE_AA, shift=SHIFT)
            cv2.polylines(core, [pts], False, alpha, 3, cv2.LINE_AA, shift=SHIFT)
            glow = cv2.GaussianBlur(glow, (0, 0), 4.8)
            img_f = img_f + glow[..., None] * np.array((246, 166, 86), f32) * 0.75 + core[..., None] * np.array((255, 232, 184), f32) * 0.95

        ia = int(255 * alpha)
        # Callout pinned cleanly bottom-left of box in open ocean (ZERO collision with Galápagos!)
        bx, by, bvis = project_vec(cam, ll_to_vec(-7.5, -90.0)[None, :])
        if bvis[0]:
            x, y = float(bx[0]), float(by[0])
            tx, ty = x - 34, y + 66
            od = ImageDraw.Draw(ov)
            od.line([(x, y), (tx + 8, ty - 16)], fill=GOLD + (int(220 * alpha),), width=2)
            draw_text_soft(ov, (tx, ty - 12), "Niño-1+2  ·  Off Peru", font(INTER_B, 28), PAPER + (ia,), anchor="rm", shadow_alpha=255, blur=9)
            draw_text_soft(ov, (tx, ty + 22), "+6.0°C above normal", font(INTER_B, 27), GOLD + (ia,), anchor="rm", shadow_alpha=255, blur=9)
        # Subtle geographic anchor labels (Peru, Ecuador, Galápagos — all cleanly separated!)
        for glt, glo, gtxt, anc in [(-12.2, -73.6, "Peru", "lm"), (-1.5, -78.2, "Ecuador", "lm"), (1.8, -91.2, "Galápagos", "mm")]:
            gx, gy, gvis = project_vec(cam, ll_to_vec(glt, glo)[None, :])
            if gvis[0]:
                draw_text_soft(ov, (float(gx[0]), float(gy[0])), gtxt, font(INTER_R, 23), PAPER + (int(235 * alpha),), anchor=anc, shadow_alpha=250, blur=8)
        return np.clip(img_f, 0.0, 255.0)

    def draw_history_bars(self, ov, t, alpha=1.0):
        """Ultra-minimal editorial 4-bar Nino-3.4 weekly peak comparison (ZERO chart box clutter!)."""
        if alpha <= 0.02:
            return
        ia = int(255 * alpha)
        items = [
            ("1982", 2.6, STONE, 0.55),
            ("1997", 2.3, STONE, 0.55),
            ("2015", 3.0, COPPER_LIGHT, 0.72),
            ("2026", 3.6, GOLD, 1.00),
        ]
        y_base = 1462
        max_h = 80.0
        xs = [W // 2 - 255, W // 2 - 85, W // 2 + 85, W // 2 + 255]
        od = ImageDraw.Draw(ov)
        od.line([(xs[0] - 58, y_base), (xs[-1] + 58, y_base)], fill=STONE_DIM + (int(110 * alpha),), width=2)
        for i, ((yr, val, col, wt), x) in enumerate(zip(items, xs)):
            grow = ease_out3((t - 36.2 - i * 0.22) / 0.90)
            bh = max_h * (val / 3.6) * grow
            bw = 56
            fill_a = int((225 if yr == "2026" else 155) * alpha)
            od.rounded_rectangle([x - bw // 2, y_base - bh, x + bw // 2, y_base], 7, fill=col + (fill_a,))
            draw_text_soft(ov, (x, y_base - bh - 28), f"+{val:.1f}°C",
                           font(INTER_B, 31 if yr == "2026" else 24),
                           col + (int(255 * alpha * min(1.0, grow * 1.4)),), shadow_alpha=225)
            draw_text_soft(ov, (x, y_base + 24), yr, font(INTER_B if yr == "2026" else INTER_R, 23),
                           (PAPER if yr == "2026" else STONE) + (ia,), shadow_alpha=185)
        draw_text_soft(ov, (W // 2, 1322), "Niño-3.4 peak weekly anomaly (NOAA, 1991–2020 base)",
                       font(INTER_R, 21), STONE + (int(225 * alpha),), shadow_alpha=185)

    def render_globe_scene(self, t, is_cover=False):
        cam = make_cam(*(cam_at(0.0) if is_cover else cam_at(t)))

        # Compute Act-specific OISST morph (0=Dec 2021 cool <-> 1=Dec 2026 Super El Nino!) & wind direction
        if is_cover or t < 4.35:
            morph_u, sst_op, w_dir, w_str, w_a = 1.0, 1.0, +1.0, 0.55, 0.45
        elif t < 15.65:
            # 4.35..8.20: Cool Dec 2021 baseline + brisk WEST trades; 8.20..12.80: LIVE SLOSH MORPH -> Dec 2026!
            morph_u = ease5((t - 8.20) / 4.40)
            sst_op = 1.0
            # Wind smoothly slows from -1.0 (west) through 0.0 -> +0.85 (weakened/reversing east!)
            w_dir = -1.0 + 2.0 * ease5((t - 7.80) / 3.40)
            w_str = 1.0 - 0.35 * morph_u
            w_a = 0.88
        elif t < 24.30:
            morph_u, sst_op, w_dir, w_str, w_a = 1.0, 1.0, +1.0, 0.45, 0.35
        elif t < 35.80:
            morph_u, sst_op, w_dir, w_str, w_a = 1.0, 0.92, +1.0, 0.40, 0.25
        else:
            morph_u, sst_op, w_dir, w_str, w_a = 1.0, 1.0, +1.0, 0.45, 0.35

        img_f = self.render_globe(t, cam, morph_u=morph_u, sst_opacity=sst_op)
        img_f = self.draw_equator_line(img_f, cam, alpha=0.40)
        img_f = self.draw_trade_winds(img_f, cam, t, direction=w_dir, strength=w_str, alpha=w_a)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if not is_cover and 15.65 <= t < 24.30:
            na = ease5(min(1.0, (t - 15.90) / 0.50, (24.15 - t) / 0.40))
            img_f = self.draw_nino12_box(img_f, ov, cam, t, alpha=na)

        if not is_cover and 24.30 <= t < 35.80:
            ta = ease5(min(1.0, (t - 24.65) / 0.55, (35.55 - t) / 0.45))
            img_f = self.draw_teleconnection_arcs(img_f, cam, t, alpha=ta)

        frame = Image.fromarray(img_f.astype(np.uint8)).convert("RGBA")
        frame.alpha_composite(self.scrim)

        # Clean region labels during Act 4 teleconnection ripples
        if not is_cover and 25.0 <= t < 35.6:
            la = ease5(min(1.0, (t - 25.0) / 0.5, (35.6 - t) / 0.5))
            for rlt, rlo, rtxt, rsub, rcol in [
                (-16.0, 146.0, "Indonesia & Aus", "Hotter & drier", COPPER_LIGHT),
                (26.0, -104.0, "Americas", "Heavier rains", ICE_CORE),
            ]:
                rx, ry, rvis = project_vec(cam, ll_to_vec(rlt, rlo)[None, :])
                if rvis[0]:
                    draw_text_soft(ov, (float(rx[0]), float(ry[0]) - 14), rtxt, font(INTER_B, 27), PAPER + (int(245 * la),), shadow_alpha=245)
                    draw_text_soft(ov, (float(rx[0]), float(ry[0]) + 18), rsub, font(INTER_B, 23), rcol + (int(245 * la),), shadow_alpha=245)

        # Top eyebrow + Gloock headline (survives 9:16, 4:5 Feed, and 3:4 Grid!)
        if is_cover or t < 4.35:
            ha = 1.0 if is_cover else (1.0 - ease5((t - 3.90) / 0.40))
            ia = int(255 * ha)
            draw_text_soft(ov, (W // 2, 260), "NOAA satellite ocean map  ·  December 2026", font(INTER_R, 24), GOLD + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2, 340), "Right now, this sea", font(GLOOCK, 80), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 424), "is up to 6°C too warm.", font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 496), "And it's reshaping Earth's weather.", font(INTER_B, 32), COPPER_LIGHT + (ia,), shadow_alpha=205)
        else:
            if t < 15.65:
                ey, hd = "Normal Dec 2021  →  Dec 2026", "The great slosh."
                ta = ease5((t - 4.55) / 0.45)
            elif t < 24.30:
                ey, hd = "Named by Peruvian fishermen", "El Niño."
                ta = ease5((t - 15.85) / 0.45)
            elif t < 35.80:
                ey, hd = "Global weather ripple", "One warm engine."
                ta = ease5((t - 24.50) / 0.45)
            else:
                ey, hd = "NOAA weekly Niño-3.4 peak", "Since 1981."
                ta = ease5((t - 36.00) / 0.45)
            ia = int(255 * ta)
            draw_text_soft(ov, (W // 2, 272), ey, font(INTER_R, 24), STONE + (ia,), shadow_alpha=235, blur=8)
            draw_text_soft(ov, (W // 2, 356), hd, font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=245, blur=9)

        # Act 2 live Niño-3.4 thermometer morph counter floating in pure plum space!
        if not is_cover and 4.65 <= t <= 15.40:
            ra = ease5(min(1.0, (t - 4.65) / 0.45, (15.40 - t) / 0.35))
            val = -1.04 * (1.0 - morph_u) + 3.66 * morph_u
            lbl = "Dec 2021 cool baseline" if morph_u < 0.25 else ("Dec 2026 El Niño peak" if morph_u > 0.78 else "Trade winds reversing east →")
            col = ICE if val < 0.0 else GOLD
            draw_text_soft(ov, (W // 2, 1406), f"{val:+.1f}°C", font(INTER_B, 68), col + (int(255 * ra),), shadow_alpha=225)
            draw_text_soft(ov, (W // 2, 1460), f"Niño-3.4 (OISST v2.1)  ·  {lbl}", font(INTER_R, 23), STONE + (int(240 * ra),), shadow_alpha=200)

        # Act 5 minimal 4-bar peak comparison
        if not is_cover and 36.00 <= t <= 43.30:
            ba = ease5(min(1.0, (t - 36.00) / 0.45, (43.30 - t) / 0.35))
            self.draw_history_bars(ov, t, alpha=ba)

        if not is_cover:
            for a, b, lines in CAPTIONS:
                if a <= t <= b:
                    al = ease5(min(1.0, (t - a) / 0.25, (b - t) / 0.24))
                    cy_c, lh = 1554, 52
                    y0 = cy_c - (len(lines) - 1) * lh / 2.0
                    f_cap = font(INTER_B, 40)
                    for i, spans in enumerate(lines):
                        draw_rich_line(ov, W // 2, y0 + i * lh, spans, f_cap, alpha=al, shadow_alpha=235)
                    break

        # Subtle ultra-clean horizontal thermal scale bar on Hook/Cover & Act 2 (decoded in 0.5s on mute!)
        if is_cover or (4.65 <= t <= 15.40):
            sa_ = 1.0 if is_cover else ease5(min(1.0, (t - 4.65) / 0.45, (15.40 - t) / 0.35))
            bw, bh = 280, 8
            bx0 = W // 2 - bw // 2
            by0 = 1628 if is_cover else 1298
            bar = np.zeros((bh, bw, 4), dtype=np.uint8)
            xs_b = np.linspace(-4.0, 6.0, bw, dtype=f32)[None, :].repeat(bh, axis=0)
            brgb, ba_ = ssta_to_overlay_rgb(xs_b)
            # Base dark indigo strip + thermal color overlay
            base_c = np.array((0.08, 0.11, 0.24), f32)
            comp = base_c[None, None, :] * (1.0 - ba_[..., None]) + brgb * ba_[..., None]
            bar[..., :3] = np.clip(comp * 255.0, 0, 255).astype(np.uint8)
            bar[..., 3] = int(235 * sa_)
            b_img = Image.fromarray(bar)
            b_msk = Image.new("L", (bw, bh), 0)
            ImageDraw.Draw(b_msk).rounded_rectangle([0, 0, bw, bh], 4, fill=255)
            frame.paste(b_img, (bx0, by0), b_msk)
            draw_text_soft(ov, (bx0 - 12, by0 + bh // 2), "−4°C", font(INTER_R, 19), ICE + (int(235 * sa_),), anchor="rm", shadow_alpha=185)
            draw_text_soft(ov, (W // 2, by0 + bh + 16), "sea temperature vs normal", font(INTER_R, 18), STONE + (int(210 * sa_),), shadow_alpha=180)
            draw_text_soft(ov, (bx0 + bw + 12, by0 + bh // 2), "+6°C", font(INTER_B, 19), GOLD + (int(245 * sa_),), anchor="lm", shadow_alpha=185)

        draw_text_soft(ov, (W // 2, 214), "warmsector.com", font(INTER_B, 25), STONE + (225,), shadow_alpha=155)
        ov.alpha_composite(self.wm_sm, (W // 2 - self.wm_sm.width // 2, 1698))
        draw_text_soft(ov, (W // 2, 1756), "NOAA OISST v2.1 & CPC wksst9120 (Dec 2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (195,), shadow_alpha=120)
        frame.alpha_composite(ov)

        if not is_cover:
            for ct, half_d in CHAPTER_DIPS:
                d = abs(t - ct)
                if d < half_d:
                    blk = 1.0 - ease5(d / half_d)
                    frame.alpha_composite(Image.new("RGBA", (W, H), BG_INK + (int(round(255 * blk)),)))
        return frame

    def render_close(self, t):
        assert self.print_close_src is not None
        lt = max(0.0, t - XF_START)
        a = ease5(lt / 0.85)
        frame = Image.new("RGBA", (W, H), BG_INK + (255,))
        ux, uy = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4))
        aura = np.exp(-(((ux) / 1.15) ** 2 + ((uy + 0.02) / 0.72) ** 2))
        ar = np.zeros((H // 4, W // 4, 4), dtype=np.uint8)
        ar[..., 0], ar[..., 1], ar[..., 2] = 152, 98, 108
        ar[..., 3] = np.clip(aura * 26.0 * a, 0, 255).astype(np.uint8)
        frame.alpha_composite(Image.fromarray(ar).resize((W, H), Image.BILINEAR))

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ia = int(255 * a)
        draw_text_soft(ov, (W // 2, 254), "Every sunrise, storm and season of your town", font(INTER_R, 27), STONE + (ia,), shadow_alpha=0)
        draw_text_soft(ov, (W // 2, 344), "A year of skies.", font(GLOOCK, 88), PAPER + (ia,), shadow_alpha=0)

        pw = 870
        src = self.print_close_src
        z = 1.0 + 0.036 * ease5(lt / 7.8)
        sw, sh = src.size
        cw, ch = sw / z, sh / z
        framed = src.crop(((sw - cw) / 2, (sh - ch) / 2, (sw + cw) / 2, (sh + ch) / 2)).resize((pw, pw), Image.LANCZOS).convert("RGBA")
        px, py = (W - pw) // 2, 444
        sh_ov = Image.new("RGBA", (pw + 80, pw + 80), (0, 0, 0, 0))
        ImageDraw.Draw(sh_ov).rounded_rectangle([40, 56, pw + 40, pw + 56], 16, fill=(4, 4, 10, int(185 * a)))
        frame.alpha_composite(sh_ov.filter(ImageFilter.GaussianBlur(22)), (px - 40, py - 40))
        msk = Image.new("L", (pw, pw), 0)
        ImageDraw.Draw(msk).rounded_rectangle([0, 0, pw, pw], 14, fill=ia)
        frame.paste(framed, (px, py), msk)

        draw_text_soft(ov, (W // 2, 1404), "Drawn from real weather data.", font(INTER_B, 34), STONE + (ia,), shadow_alpha=0)
        draw_text_soft(ov, (W // 2, 1476), "warmsector.com", font(INTER_B, 42), COPPER_LIGHT + (ia,), shadow_alpha=0)
        wmc = self.wm_lg.copy()
        wmc.putalpha(wmc.getchannel("A").point(lambda v: int(v * a)))
        ov.alpha_composite(wmc, (W // 2 - wmc.width // 2, 1554))
        draw_text_soft(ov, (W // 2, 1756), "NOAA OISST v2.1 & CPC wksst9120 (Dec 2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (int(180 * a),), shadow_alpha=0)
        frame.alpha_composite(ov)
        return frame

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        return self.render_close(t + 0.45)


def run_check_only():
    w = ElNinoWorld()
    out_cover = os.path.join(HERE, "cover-elnino.jpg")
    out_feed = os.path.join(HERE, "cover-elnino-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-elnino.jpg")

    cov = w.render_globe_scene(0.0, is_cover=True).convert("RGB")
    cov.save(out_cover, quality=94)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved cover & 4:5 crop:", out_cover, flush=True)

    ts = [0.6, 6.2, 10.6, 13.8, 19.6, 28.8, 33.4, 39.6, 47.0]
    lbs = [
        "0.6s · Hook Peak",
        "6.2s · Dec 2021 Cool",
        "10.6s · Slosh Morph",
        "13.8s · Dec 2026 Peak",
        "19.6s · Peru Nino-1+2",
        "28.8s · Global Ripples",
        "33.4s · Rain vs Dry",
        "39.6s · 1982-2026 Bars",
        "47.0s · A year of skies.",
    ]
    tw, th, pad = 340, 604, 14
    sheet = Image.new("RGB", (tw * 3 + pad * 4, th * 3 + pad * 4), (12, 10, 20))
    dr = ImageDraw.Draw(sheet)
    lf = font(INTER_B, 19)
    for i, (ct, lb) in enumerate(zip(ts, lbs)):
        fr = w.render_frame(ct).convert("RGB").resize((tw, th), Image.LANCZOS)
        r, c = divmod(i, 3)
        x, y = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(fr, (x, y))
        dr.rounded_rectangle([x + 8, y + 8, x + 280, y + 36], 6, fill=(12, 10, 20))
        dr.text((x + 14, y + 11), lb, font=lf, fill=PAPER)
    sheet.save(out_sheet, quality=92)
    print("Saved check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = ElNinoWorld()
    cmd = [
        ff, "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        proc.stdin.write(w.render_globe_scene(fi / FPS).convert("RGB").tobytes())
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
