"""render_equator_v4.py: Viral 1M-grade voice-locked renderer for
"Every Hurricane Avoids This One Line." (4,221 real NOAA IBTrACS tracks, 1980-2026).

Upgrades over v3:
- Frame 0 mid-action scroll-stop hook (all 4,221 tracks glowing + 160 live comet tracers)
- Subpixel anti-aliased tracks & razor-clean copper-gold 0 deg equator (shift=4 LINE_AA)
- Travelling luminous energy wave along the equator + hairline +/-5 deg corridor guides
- Large animated rotating Coriolis spiral rings directly over the ocean (CCW N / CW S)
- Real Typhoon Vamei (Dec 2001, idx=1965) animated track draw-on past Singapore (1.5 deg N)
- Clean zero-overlap Indian Ocean payoff (globe lifted cleanly to scy=845 for 0 / 2,230)
- Exact Sulafat voice-locked phrase captions & roll-up counters inside 9:16/4:5/3:4 safe zones
- Dual mode: `--check-only` (local cover + 9-frame sheet + 4:5 crop check) OR `--part i n out` (runners)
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
# Support both local repo layout and standalone GitHub runner layout
if os.path.exists(os.path.join(HERE, "data/day_4k.jpg")):
    RUNNER_MODE = True
    DATA_DIR = os.path.join(HERE, "data")
    DAY_WORLD = os.path.join(DATA_DIR, "day_4k.jpg")
    NIGHT_WORLD = os.path.join(DATA_DIR, "night_4k.jpg")
    H_WORLD = os.path.join(DATA_DIR, "h_2k.npz")
    TRACKS_PATH = os.path.join(DATA_DIR, "tracks.npz")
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
    TRACKS_PATH = os.path.join(HERE, "data/tracks.npz")
    FACTS_PATH = os.path.join(HERE, "data/facts.json")
    FONTS_DIR = os.path.join(ROOT, "studio/jobs/history/fonts/static")
    GLOOCK = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
    PRINT_CLOSE_PATH = os.path.join(ROOT, "products/shop/skies-dusk-framed.jpg")

W, H, FPS = 1080, 1920, 30
GLOBE_DUR = 45.0        # 1,350 globe frames rendered on 20 parallel runners
XF_START = 44.10        # 0.90s silky crossfade into "A year of skies."
TOTAL_DUR = 52.00       # Clean resolve ~1.9s after Sulafat finishes at 50.07s
N_GLOBE = int(round(GLOBE_DUR * FPS))
SUB = 16                # 4-bit subpixel shift for cv2.polylines anti-aliasing
SHIFT = 4

f32 = np.float32

BG_INK = (18, 15, 29)
PAPER = (246, 242, 235)
STONE = (206, 200, 214)
STONE_DIM = (146, 140, 162)
COPPER = (212, 118, 108)
COPPER_LIGHT = (240, 184, 146)
GOLD = (248, 214, 148)
ROSE_BRIGHT = (244, 156, 134)
ICE = (158, 210, 255)
ICE_CORE = (214, 236, 255)

# Exact Typhoon Vamei (Dec 2001) track index verified in tracks.npz
VAMEI_IDX = 1965
VAMEI_PEAK_LAT = 1.5
VAMEI_PEAK_LON = 104.4
SG_LAT = 1.35
SG_LON = 103.82

# Voice-locked timeline (aligned to tightened take1.wav placements!)
# P1:  0.08 ->  3.91  "Nearly every hurricane on Earth avoids this one line."
# P2:  4.26 -> 15.03  "Here are more than four thousand real tropical storms... not a single one crossed"
# P3: 15.46 -> 29.88  "Why? Storms need Earth's spin... CCW / CW... drops to zero..."
# P4: 30.30 -> 37.80  "Typhoon Vamei formed just 1.5° off the equator, beside Singapore..."
# P5: 38.22 -> 44.40  "Four thousand storms. Zero crossings. Send this to someone..."
# P6: 45.10 -> 50.07  "Every sunrise, storm, and season of your town — at warmsector.com."

# Hypnotic ocean-first camera path — ZERO dead land frames, zero overlap with stats!
CAM_KEYS = [
    (0.00,  2.5,  122.0, 2.24, 36.0, 1085),  # Cover/Hook: luxurious space below title + massive packed globe!
    (4.10,  2.5,  132.0, 2.24, 36.0, 1070),  # Gentle drift east as hook fades
    (6.20,  2.0,  146.0, 2.40, 37.5,  850),  # Match spacious payoff framing so 4,221 / 0 crossed sit in pure plum!
    (11.00, 2.0,  164.0, 2.40, 37.5,  850),  # Vast Pacific double-ribbon + ±5° corridor
    (14.60, 2.0,  154.0, 2.40, 37.5,  850),  # Hold lifted cleanly until '0 crossed' finishes fading!
    (16.60, 2.0,  140.0, 2.22, 36.0,  945),  # Smooth drop toward WPac for large Coriolis spirals
    (18.00, 1.5,  134.0, 2.18, 36.0,  945),  # Hold steady while CCW / CW spirals spin!
    (29.40, 1.5,  131.0, 2.18, 36.0,  945),
    (31.80, 2.8,  104.5, 1.52, 35.0,  970),  # Dramatic push right into Singapore & Vamei!
    (37.40, 2.6,  100.5, 1.50, 35.0,  970),  # Track Vamei bending away from equator
    (39.60, 2.0,   76.0, 2.40, 37.5,  860),  # Pull out: Indian Ocean symmetry, spacious 0 / 2,230 below!
    (45.20, 2.0,   71.0, 2.42, 37.5,  860),
]

# Tight phrase-level captions synchronized verbatim to tightened take1.wav
# Each entry: (t0, t1, lines) where each line is a list of (text, color) spans
CAPTIONS = [
    (4.26,  8.85, [[("More than ", PAPER), ("4,000 real tropical storms", GOLD)], [("recorded since 1980.", PAPER)]]),
    (9.20, 12.60, [[("Hurricanes, typhoons,", PAPER)], [("and cyclones.", PAPER)]]),
    (12.75, 15.10, [[("Not a single one", GOLD)], [("crossed the equator.", PAPER)]]),

    (15.50, 18.85, [[("Storms need ", PAPER), ("Earth's spin", COPPER_LIGHT)], [("to wind up.", PAPER)]]),
    (19.05, 21.65, [[("North of the line:", PAPER)], [("counter-clockwise.", COPPER_LIGHT)]]),
    (21.75, 23.45, [[("South of it:", PAPER)], [("clockwise.", ICE)]]),
    (23.60, 27.15, [[("Right on the equator,", PAPER)], [("that spin drops to ", PAPER), ("zero.", GOLD)]]),
    (27.25, 29.95, [[("A storm simply can't", PAPER)], [("hold a swirl.", PAPER)]]),

    (30.30, 35.50, [[("Typhoon Vamei formed at ", PAPER), ("1.5°N —", GOLD)], [("right beside Singapore.", PAPER)]]),
    (35.65, 37.88, [[("And still ", PAPER), ("never crossed.", GOLD)]]),

    (38.22, 41.90, [[("4,221 storms.", PAPER), ("  0 crossings.", GOLD)]]),
    (42.02, 44.50, [[("Send this to someone", PAPER)], [("who'd never believe it.", COPPER_LIGHT)]]),
]


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ease_out3(x):
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def cam_at(t):
    if t <= CAM_KEYS[0][0]:
        return CAM_KEYS[0][1:]
    if t >= CAM_KEYS[-1][0]:
        return CAM_KEYS[-1][1:]
    for i in range(len(CAM_KEYS) - 1):
        t0, *v0 = CAM_KEYS[i]
        t1, *v1 = CAM_KEYS[i + 1]
        if t0 <= t <= t1:
            u = ease5((t - t0) / max(1e-6, t1 - t0))
            la = v0[0] + (v1[0] - v0[0]) * u
            dlo = ((v1[1] - v0[1] + 180.0) % 360.0) - 180.0
            lo = v0[1] + dlo * u
            dist = v0[2] + (v1[2] - v0[2]) * u
            fov = v0[3] + (v1[3] - v0[3]) * u
            scy = v0[4] + (v1[4] - v0[4]) * u
            return (la, lo, dist, fov, scy)
    return CAM_KEYS[-1][1:]


def ll_to_vec(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)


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


def draw_text_soft(ov, xy, text, fnt, fill, anchor="mm", shadow_alpha=200, dy=3, blur=7):
    ia = fill[3] if len(fill) == 4 else 255
    if ia <= 2:
        return
    x, y = xy
    tw = int(ImageDraw.Draw(ov).textlength(text, font=fnt)) + 68
    th = int(fnt.size * 1.95) + 44
    st = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ax = {"mm": tw // 2, "lm": 34, "rm": tw - 34}[anchor]
    ay = th // 2
    if shadow_alpha > 0:
        ImageDraw.Draw(st).text((ax, ay + dy), text, font=fnt,
                                fill=(6, 4, 14, int(shadow_alpha * (ia / 255.0))), anchor=anchor)
        st = st.filter(ImageFilter.GaussianBlur(blur))
    ImageDraw.Draw(st).text((ax, ay), text, font=fnt, fill=fill, anchor=anchor)
    ov.alpha_composite(st, (int(round(x - ax)), int(round(y - ay))))


def draw_rich_line(ov, cx, cy, spans, fnt, alpha=1.0, shadow_alpha=230):
    """Centered multi-color single line with soft dark shadow (ZERO boxes!)."""
    ia = int(255 * alpha)
    if ia <= 2:
        return
    d0 = ImageDraw.Draw(ov)
    widths = [d0.textlength(txt, font=fnt) for txt, _ in spans]
    total_w = sum(widths)
    tw = int(total_w) + 72
    th = int(fnt.size * 1.95) + 44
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


class EquatorWorld:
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

        # Load ALL 4,221 real NOAA IBTrACS tracks (1980-2026)
        tr = np.load(TRACKS_PATH)
        self.tr_lat = tr["lat"].astype(np.float64)
        self.tr_lon = tr["lon"].astype(np.float64)
        la = np.radians(self.tr_lat)
        lo = np.radians(self.tr_lon)
        self.tr_vec = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
        self.tr_wind = tr["wind"]
        self.tr_start = tr["start"]
        self.tr_end = tr["end"]
        self.tr_peak = tr["peak"]
        self.tr_season = tr["season"]

        # Precompute storm segment pairs (i -> i+1) excluding jumps > ~8 deg
        seg_a, seg_b, seg_north, seg_strong, seg_bin = [], [], [], [], []
        for s_i in range(len(self.tr_start)):
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            if b - a < 2:
                continue
            pk = float(self.tr_peak[s_i])
            ia = np.arange(a, b - 1)
            seg_a.append(ia)
            seg_b.append(ia + 1)
            seg_north.append(self.tr_lat[ia] >= 0.0)
            seg_strong.append(np.full(len(ia), pk >= 64.0, dtype=bool))
            seg_bin.append(np.full(len(ia), s_i % 14, dtype=np.int8))
        self.seg_a = np.concatenate(seg_a)
        self.seg_b = np.concatenate(seg_b)
        self.seg_north = np.concatenate(seg_north)
        self.seg_strong = np.concatenate(seg_strong)
        self.seg_bin = np.concatenate(seg_bin)
        dv = np.linalg.norm(self.tr_vec[self.seg_a] - self.tr_vec[self.seg_b], axis=1)
        ok = dv < 0.16
        self.seg_a = self.seg_a[ok]
        self.seg_b = self.seg_b[ok]
        self.seg_north = self.seg_north[ok]
        self.seg_strong = self.seg_strong[ok]
        self.seg_bin = self.seg_bin[ok]

        # Build 160 curated LIVE storm comet tracers (real historical tracks moving in true direction!)
        rng = np.random.default_rng(2001)
        n_cands, s_cands = [], []
        for s_i in range(len(self.tr_start)):
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            if b - a < 18 or b - a > 95 or self.tr_peak[s_i] < 65:
                continue
            lats = self.tr_lat[a:b]
            if np.max(np.abs(np.diff(lats))) > 5.0:
                continue
            # Check no antimeridian jump distortion (already in 3D vec space!)
            if np.max(np.linalg.norm(np.diff(self.tr_vec[a:b], axis=0), axis=1)) > 0.12:
                continue
            # Favor scenic equatorial-approaching storms (start within 22 deg of equator!)
            if abs(lats[0]) > 22.0:
                continue
            if lats.mean() >= 0:
                n_cands.append(s_i)
            else:
                s_cands.append(s_i)
        rng.shuffle(n_cands)
        rng.shuffle(s_cands)
        chosen = [(i, True) for i in n_cands[:105]] + [(i, False) for i in s_cands[:75]]
        self.comets = []
        for k, (s_i, is_n) in enumerate(chosen):
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            self.comets.append({
                "vecs": self.tr_vec[a:b],
                "is_n": is_n,
                "phase": float(rng.uniform(0.0, 1.0)),
                "speed": float(rng.uniform(0.095, 0.155)),
                "tail": float(rng.uniform(0.22, 0.36)),
                "bright": float(rng.uniform(0.75, 1.05)),
            })

        # Smoothly upsampled real Typhoon Vamei (Dec 2001) track in unit-sphere coords
        va, vb = int(self.tr_start[VAMEI_IDX]), int(self.tr_end[VAMEI_IDX])
        vlat = self.tr_lat[va:vb]
        vlon = self.tr_lon[va:vb]
        u_orig = np.linspace(0.0, 1.0, len(vlat))
        u_fine = np.linspace(0.0, 1.0, 140)
        f_la = np.radians(np.interp(u_fine, u_orig, vlat))
        f_lo = np.radians(np.interp(u_fine, u_orig, vlon))
        self.vamei_vecs = np.stack([np.cos(f_la) * np.cos(f_lo), np.cos(f_la) * np.sin(f_lo), np.sin(f_la)], axis=-1)
        self.vamei_peak_vec = ll_to_vec(VAMEI_PEAK_LAT, VAMEI_PEAK_LON)[None, :]
        self.sg_vec = ll_to_vec(SG_LAT, SG_LON)[None, :]

        # Stars + ultra-subtle film grain
        g = np.random.default_rng(1980)
        sv = g.normal(size=(5200, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.pareto(2.4, 5200) * 0.14 + 0.04
        self.grain = (np.random.default_rng(2026).standard_normal((H, W)).astype(f32) * 0.0075)[..., None]

        # Precompute unit-sphere curves for equator & +/-5 deg guides
        lons = np.linspace(-180.0, 180.0, 720)
        lo_r = np.radians(lons)
        self.eq_vecs = np.stack([np.cos(lo_r), np.sin(lo_r), np.zeros_like(lo_r)], axis=-1)
        self.eq_lons = lons
        self.p5_vecs = np.stack([np.cos(math.radians(5.0)) * np.cos(lo_r),
                                 np.cos(math.radians(5.0)) * np.sin(lo_r),
                                 np.full_like(lo_r, math.sin(math.radians(5.0)))], axis=-1)
        self.m5_vecs = np.stack([np.cos(math.radians(-5.0)) * np.cos(lo_r),
                                 np.cos(math.radians(-5.0)) * np.sin(lo_r),
                                 np.full_like(lo_r, math.sin(math.radians(-5.0)))], axis=-1)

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

    def render_globe(self, t, cam):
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
        # Subtle atmospheric rim tint — upper warm rose-violet fading to cool sapphire
        sky = (sky
               + air * np.array((0.40, 0.46, 0.84), f32) * 0.90
               + air_wide * np.array((0.18, 0.15, 0.34), f32) * 0.85)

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

            gx = cv2.Sobel(el, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(el, cv2.CV_32F, 0, 1, scale=0.125)
            sh = np.clip((gx * -0.56 + gy * -0.48) / 1600.0, -0.58, 0.68)[..., None]

            lum_d = dy.mean(axis=-1, keepdims=True)
            g_col = np.clip(lum_d * 0.42 + dy * 0.58, 0.0, 1.0) ** 0.92
            land_rgb = (g_col * np.array((0.26, 0.27, 0.42), f32) * 0.68
                        + np.array((0.032, 0.028, 0.060), f32)) * (1.0 + sh * 0.62)
            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea_rgb = (np.array((0.044, 0.064, 0.162), f32) * (1.0 - 0.46 * dep)
                       + np.array((0.020, 0.032, 0.098), f32) * (0.46 * dep))

            # Subtle forbidden ±5° corridor dark whisper
            eq_band = np.exp(-((lat / 4.4) ** 2))[..., None]
            sea_rgb = sea_rgb * (1.0 - 0.26 * eq_band) + np.array((0.015, 0.012, 0.030), f32) * (0.26 * eq_band)

            # Soft equatorial specular glint drifting subtly across the sea
            glint_lon = ((t * 4.5 + 115.0) % 360.0) - 180.0
            dlon = ((lon - glint_lon + 180.0) % 360.0) - 180.0
            glint = np.exp(-((lat / 24.0) ** 2 + (dlon / 42.0) ** 2))[..., None]
            sea_rgb = sea_rgb + glint * np.array((0.035, 0.048, 0.095), f32)

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            gnd = gnd + cs * np.array((0.68, 0.66, 0.78), f32) * 0.34
            bl = cv2.GaussianBlur(lt, (0, 0), 2.6)[..., None]
            gnd = gnd + (lt[..., None] * np.array((1.28, 0.92, 0.48), f32)
                         + bl * np.array((0.52, 0.30, 0.12), f32)) * 0.78 * ld

            cv_ang = np.clip(-(d0.astype(f32) * P0 + d1.astype(f32) * P1 + d2.astype(f32) * P2), 0.02, 1.0)
            am = (1.0 - np.exp(-0.046 / np.maximum(cv_ang, 0.05)))[..., None]
            gnd = gnd * (1.0 - am * 0.72) + np.array((0.20, 0.24, 0.50), f32) * (am * 0.72)
            aa = np.clip((1.0 - per.astype(f32)) * f / nr.astype(f32) / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0)[..., None] * (b < 0.0)[..., None]
            out = gnd * aa + sky * (1.0 - aa)

        br = np.maximum(out - 0.72, 0.0)
        out = out + cv2.GaussianBlur(br, (0, 0), 5) * 0.28 + cv2.GaussianBlur(br, (0, 0), 22) * 0.18
        out = np.clip(1.0 - np.exp(-out * 1.48), 0.0, 1.0) ** (1.0 / 1.48)
        out = np.clip(out + self.grain, 0.0, 1.0)
        return (out * 255.0).astype(np.float32)

    def draw_tracks_and_comets(self, img_f, cam, t, base_opacity=0.92, comet_opacity=1.0, dim_others=0.0):
        """Subpixel anti-aliased additive density of ALL 4,221 tracks + 160 living storm comet tracers!"""
        px, py, vis = project_vec(cam, self.tr_vec)
        va = vis[self.seg_a] & vis[self.seg_b]
        if np.any(va):
            ia = self.seg_a[va]
            ib = self.seg_b[va]
            is_n = self.seg_north[va]
            bins = self.seg_bin[va]

            x0 = np.round(px[ia] * SUB).astype(np.int32)
            y0 = np.round(py[ia] * SUB).astype(np.int32)
            x1 = np.round(px[ib] * SUB).astype(np.int32)
            y1 = np.round(py[ib] * SUB).astype(np.int32)
            on = ((x0 >= -20 * SUB) & (x0 <= (W + 20) * SUB) & (y0 >= -20 * SUB) & (y0 <= (H + 20) * SUB)
                  & (x1 >= -20 * SUB) & (x1 <= (W + 20) * SUB) & (y1 >= -20 * SUB) & (y1 <= (H + 20) * SUB))
            x0, y0, x1, y1, is_n, bins = x0[on], y0[on], x1[on], y1[on], is_n[on], bins[on]

            acc_n = np.zeros((H, W), dtype=np.float32)
            acc_s = np.zeros((H, W), dtype=np.float32)
            layer = np.zeros((H, W), dtype=np.uint8)
            for b_i in range(14):
                mn = is_n & (bins == b_i)
                if np.any(mn):
                    layer.fill(0)
                    segs = np.stack([np.stack([x0[mn], y0[mn]], axis=1), np.stack([x1[mn], y1[mn]], axis=1)], axis=1)
                    cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                    acc_n += layer.astype(np.float32) / 255.0
                ms = (~is_n) & (bins == b_i)
                if np.any(ms):
                    layer.fill(0)
                    segs = np.stack([np.stack([x0[ms], y0[ms]], axis=1), np.stack([x1[ms], y1[ms]], axis=1)], axis=1)
                    cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                    acc_s += layer.astype(np.float32) / 255.0

            # Richer terracotta-rose -> champagne-amber (ZERO chalky white-pink!) & crisp cobalt -> ice!
            dn = np.tanh(acc_n * 0.135) * 1.18
            ds = np.tanh(acc_s * 0.180) * 1.24
            gn = cv2.GaussianBlur(dn, (0, 0), 3.2)
            gs = cv2.GaussianBlur(ds, (0, 0), 3.2)

            rgb_n = (dn[..., None] ** 0.96 * np.array((214, 96, 82), f32) * 0.78
                     + np.clip(dn - 0.45, 0.0, 1.0)[..., None] * np.array((246, 178, 110), f32) * 0.56
                     + gn[..., None] * np.array((198, 86, 70), f32) * 0.24)
            rgb_s = (ds[..., None] ** 0.94 * np.array((66, 122, 224), f32) * 0.80
                     + np.clip(ds - 0.48, 0.0, 1.0)[..., None] * np.array((156, 212, 255), f32) * 0.46
                     + gs[..., None] * np.array((56, 108, 212), f32) * 0.24)
            op = base_opacity * (1.0 - dim_others * 0.48)
            img_f = img_f + (rgb_n + rgb_s) * op

        # Live gliding luminous comet tracers racing along real cyclone paths!
        if comet_opacity > 0.02:
            c_n = np.zeros((H, W), dtype=np.float32)
            c_s = np.zeros((H, W), dtype=np.float32)
            head_n = np.zeros((H, W), dtype=np.float32)
            head_s = np.zeros((H, W), dtype=np.float32)
            for cm in self.comets:
                vecs = cm["vecs"]
                nv = len(vecs)
                u_head = (cm["phase"] + t * cm["speed"]) % 1.0
                # Graceful fade-in/fade-out at track genesis & dissipation
                life_fade = min(1.0, u_head / 0.12, (1.0 - u_head) / 0.15)
                if life_fade <= 0.03:
                    continue
                tail_len = cm["tail"]
                u0 = max(0.0, u_head - tail_len)
                i0 = int(u0 * (nv - 1))
                i1 = min(nv - 1, int(u_head * (nv - 1)) + 1)
                if i1 - i0 < 2:
                    continue
                sub_v = vecs[i0:i1 + 1]
                sx, sy, sv = project_vec(cam, sub_v)
                if not np.all(sv):
                    continue
                tgt = c_n if cm["is_n"] else c_s
                htgt = head_n if cm["is_n"] else head_s
                br = cm["bright"] * life_fade * comet_opacity * (1.0 - dim_others * 0.55)
                n_s = len(sx) - 1
                for j in range(n_s):
                    w_frac = (j + 1) / max(1, n_s)
                    val = float(br * (w_frac ** 1.8) * 0.95)
                    p0 = (int(round(sx[j] * SUB)), int(round(sy[j] * SUB)))
                    p1 = (int(round(sx[j + 1] * SUB)), int(round(sy[j + 1] * SUB)))
                    if -20 * SUB <= p0[0] <= (W + 20) * SUB and -20 * SUB <= p0[1] <= (H + 20) * SUB:
                        cv2.line(tgt, p0, p1, val, 2 if w_frac > 0.65 else 1, cv2.LINE_AA, shift=SHIFT)
                hx, hy = int(round(sx[-1])), int(round(sy[-1]))
                if 4 <= hx < W - 4 and 4 <= hy < H - 4:
                    cv2.circle(htgt, (hx, hy), 3, float(br * 1.15), -1, cv2.LINE_AA)

            hn_g = cv2.GaussianBlur(head_n, (0, 0), 4.0)
            hs_g = cv2.GaussianBlur(head_s, (0, 0), 4.0)
            tn_g = cv2.GaussianBlur(c_n, (0, 0), 2.2)
            ts_g = cv2.GaussianBlur(c_s, (0, 0), 2.2)
            comet_rgb = (
                (c_n + tn_g * 0.72)[..., None] * np.array((238, 152, 108), f32) * 0.62
                + (head_n + hn_g * 0.90)[..., None] * np.array((255, 224, 168), f32) * 0.74
                + (c_s + ts_g * 0.72)[..., None] * np.array((116, 190, 255), f32) * 0.64
                + (head_s + hs_g * 0.90)[..., None] * np.array((214, 240, 255), f32) * 0.74
            )
            img_f = img_f + comet_rgb

        return np.clip(img_f, 0.0, 255.0)

    def draw_equator_and_corridor(self, img_f, cam, t, eq_alpha=1.0, band_alpha=0.0):
        """Razor-clean subpixel anti-aliased copper-gold 0° equator + travelling light wave + optional ±5° guides."""
        px, py, vis = project_vec(cam, self.eq_vecs)
        eq_glow = np.zeros((H, W), dtype=np.float32)
        eq_core = np.zeros((H, W), dtype=np.float32)
        eq_pulse = np.zeros((H, W), dtype=np.float32)
        pulse_lon = ((t * 36.0 + 75.0) % 360.0) - 180.0

        seg = []
        seg_w = []
        for x, y, v, lo in zip(px, py, vis, self.eq_lons):
            if v and -120 <= x <= W + 120 and 120 <= y <= H - 120:
                seg.append([int(round(x * SUB)), int(round(y * SUB))])
                dl = ((lo - pulse_lon + 180.0) % 360.0) - 180.0
                seg_w.append(math.exp(-((dl / 22.0) ** 2)))
            else:
                if len(seg) > 1:
                    pts = np.array(seg, dtype=np.int32)
                    cv2.polylines(eq_glow, [pts], False, eq_alpha, 9, cv2.LINE_AA, shift=SHIFT)
                    cv2.polylines(eq_core, [pts], False, eq_alpha, 3, cv2.LINE_AA, shift=SHIFT)
                    for j in range(len(seg) - 1):
                        if seg_w[j] > 0.08:
                            cv2.line(eq_pulse, tuple(seg[j]), tuple(seg[j + 1]), seg_w[j] * eq_alpha, 4, cv2.LINE_AA, shift=SHIFT)
                seg, seg_w = [], []
        if len(seg) > 1:
            pts = np.array(seg, dtype=np.int32)
            cv2.polylines(eq_glow, [pts], False, eq_alpha, 9, cv2.LINE_AA, shift=SHIFT)
            cv2.polylines(eq_core, [pts], False, eq_alpha, 3, cv2.LINE_AA, shift=SHIFT)
            for j in range(len(seg) - 1):
                if seg_w[j] > 0.08:
                    cv2.line(eq_pulse, tuple(seg[j]), tuple(seg[j + 1]), seg_w[j] * eq_alpha, 4, cv2.LINE_AA, shift=SHIFT)

        eq_glow = cv2.GaussianBlur(eq_glow, (0, 0), 5.8)
        eq_pg = cv2.GaussianBlur(eq_pulse, (0, 0), 3.4)
        img_f = img_f + (
            eq_glow[..., None] * np.array((210, 108, 82), f32) * 0.64
            + eq_core[..., None] * np.array((244, 190, 114), f32) * 0.86
            + (eq_pulse + eq_pg * 0.85)[..., None] * np.array((255, 232, 182), f32) * 0.54
        )

        # Delicate dashed ±5° boundary parallels during P2 ("not a single one crossed")
        if band_alpha > 0.02:
            dash_layer = np.zeros((H, W), dtype=np.float32)
            for bvecs in (self.p5_vecs, self.m5_vecs):
                bx, by, bv = project_vec(cam, bvecs)
                for idx in range(0, len(bx) - 1, 2):
                    if idx % 6 >= 4:
                        continue
                    if bv[idx] and bv[idx + 1] and -60 <= bx[idx] <= W + 60 and 150 <= by[idx] <= H - 150:
                        cv2.line(dash_layer,
                                 (int(round(bx[idx] * SUB)), int(round(by[idx] * SUB))),
                                 (int(round(bx[idx + 1] * SUB)), int(round(by[idx + 1] * SUB))),
                                 band_alpha * 0.62, 1, cv2.LINE_AA, shift=SHIFT)
            img_f = img_f + dash_layer[..., None] * np.array((240, 212, 168), f32)

        return np.clip(img_f, 0.0, 255.0)

    def draw_coriolis_spirals(self, ov, cam, t, alpha=1.0):
        """Two gorgeous animated rotating cyclone-spin arc spirals right over the Western Pacific!"""
        if alpha <= 0.02:
            return
        # Position cleanly over the bright ocean right of Borneo / north & south of Indonesia
        configs = [
            (20.0, 134.0, +1.0, COPPER_LIGHT, GOLD, "Counter-clockwise", "NORTH", -116),
            (-20.0, 134.0, -1.0, ICE, ICE_CORE, "Clockwise", "SOUTH", +116),
        ]
        spin_rate = 1.15  # smooth calm rotation (rad/s)
        for clat, clon, sign, col_main, col_hi, label, hem, dy_lbl in configs:
            px, py, vis = project_vec(cam, ll_to_vec(clat, clon)[None, :])
            if not vis[0]:
                continue
            cx, cy = float(px[0]), float(py[0])
            r_outer = 88.0
            sz = 280
            half = sz // 2
            # Soft feathered dark-plum radial backing so spiral pops effortlessly against dense tracks (NO hard edge!)
            ux, uy = np.meshgrid(np.linspace(-1.0, 1.0, sz), np.linspace(-1.0, 1.0, sz))
            bg_r = np.exp(-((ux * ux + uy * uy) / 0.34))
            bk = np.zeros((sz, sz, 4), dtype=np.uint8)
            bk[..., 0], bk[..., 1], bk[..., 2] = 14, 10, 24
            bk[..., 3] = np.clip(bg_r * 135.0 * alpha, 0, 255).astype(np.uint8)
            ov.alpha_composite(Image.fromarray(bk), (int(cx - half), int(cy - half)))

            layer = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
            glow = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            gd = ImageDraw.Draw(glow)
            ocx, ocy = float(half), float(half)
            ia = int(255 * alpha)

            # 3 graceful logarithmic-style spiral arms with clean arrowheads!
            rot0 = t * spin_rate * sign
            for arm in range(3):
                base_a = rot0 + arm * (2.0 * math.pi / 3.0)
                pts = []
                for k in range(30):
                    u = k / 29.0
                    r = 16.0 + (r_outer - 16.0) * (1.0 - u) ** 0.90
                    ang = base_a + sign * (-1.42 * u)
                    pts.append((ocx + r * math.cos(ang), ocy - r * math.sin(ang)))
                gd.line(pts, fill=col_main + (int(155 * alpha),), width=12)
                ld.line(pts, fill=PAPER + (int(245 * alpha),), width=5)
                tip = pts[0]
                prv = pts[2]
                dx, dy = tip[0] - prv[0], tip[1] - prv[1]
                ln = math.hypot(dx, dy) + 1e-6
                ux_, uy_ = dx / ln, dy / ln
                nx, ny = -uy_, ux_
                ah = 16.0
                aw = 8.5
                tri = [
                    (tip[0] + ux_ * 6.0, tip[1] + uy_ * 6.0),
                    (tip[0] - ux_ * ah + nx * aw, tip[1] - uy_ * ah + ny * aw),
                    (tip[0] - ux_ * ah - nx * aw, tip[1] - uy_ * ah - ny * aw),
                ]
                ld.polygon(tri, fill=PAPER + (ia,))

            # Calm breathing cyclone eye dot
            er = 8.0 + 2.0 * math.sin(t * 3.8)
            ld.ellipse([ocx - er, ocy - er, ocx + er, ocy + er], outline=col_hi + (ia,), width=3)
            ld.ellipse([ocx - 3, ocy - 3, ocx + 3, ocy + 3], fill=PAPER + (ia,))

            ov.alpha_composite(glow.filter(ImageFilter.GaussianBlur(6)), (int(cx - half), int(cy - half)))
            ov.alpha_composite(layer, (int(cx - half), int(cy - half)))

            # High-contrast label floating cleanly outside spiral ring
            draw_text_soft(ov, (cx, cy + dy_lbl), f"{hem}  ·  {label}", font(INTER_B, 30), col_hi + (ia,), shadow_alpha=248, blur=8)

        # Tiny glowing "0° · ZERO SPIN" whisper right on the equator when spin drops to zero
        if t >= 23.2:
            za = ease5(min(1.0, (t - 23.2) / 0.55, (29.8 - t) / 0.55))
            epx, epy, evis = project_vec(cam, ll_to_vec(0.0, 134.0)[None, :])
            if evis[0]:
                draw_text_soft(ov, (float(epx[0]), float(epy[0]) - 28), "0°  ·  Zero spinning force", font(INTER_B, 26), GOLD + (int(248 * za),), shadow_alpha=235, blur=7)

    def draw_vamei_animated(self, img_f, ov, cam, t, alpha=1.0):
        """Traces the REAL IBTrACS Typhoon Vamei (Dec 2001) path right beside Singapore!"""
        if alpha <= 0.02:
            return img_f
        prog = ease_out3((t - 30.4) / 4.8)
        n_tot = len(self.vamei_vecs)
        n_draw = max(2, int(round(prog * n_tot)))
        px, py, vis = project_vec(cam, self.vamei_vecs[:n_draw])
        ok = vis & (px >= -40) & (px <= W + 40) & (py >= 100) & (py <= H - 100)
        if np.sum(ok) >= 2:
            pts = np.stack([np.round(px[ok] * SUB), np.round(py[ok] * SUB)], axis=1).astype(np.int32)
            glow = np.zeros((H, W), dtype=np.float32)
            core = np.zeros((H, W), dtype=np.float32)
            cv2.polylines(glow, [pts], False, alpha, 14, cv2.LINE_AA, shift=SHIFT)
            cv2.polylines(core, [pts], False, alpha, 4, cv2.LINE_AA, shift=SHIFT)
            glow = cv2.GaussianBlur(glow, (0, 0), 6.0)
            img_f = img_f + (
                glow[..., None] * np.array((244, 178, 92), f32) * 0.92
                + core[..., None] * np.array((255, 240, 200), f32) * 1.15
            )
            # Moving radiant head dot along Vamei's track!
            hx, hy = float(px[ok][-1]), float(py[ok][-1])
            head = np.zeros((H, W), dtype=np.float32)
            cv2.circle(head, (int(round(hx)), int(round(hy))), 6, alpha, -1, cv2.LINE_AA)
            hg = cv2.GaussianBlur(head, (0, 0), 8.0)
            img_f = img_f + (head + hg * 1.4)[..., None] * np.array((255, 236, 186), f32)

        # Pulsing radar halo at 1.5°N peak point + crisp Singapore dot
        vx, vy, vvis = project_vec(cam, self.vamei_peak_vec)
        sx, sy, svis = project_vec(cam, self.sg_vec)
        od = ImageDraw.Draw(ov)
        ia = int(255 * alpha)
        if vvis[0]:
            x, y = float(vx[0]), float(vy[0])
            # Expanding concentric radar pulse
            rp = (t * 0.9) % 1.0
            rr = 12.0 + 46.0 * rp
            ra = int((1.0 - rp) * 190 * alpha)
            od.ellipse([x - rr, y - rr, x + rr, y + rr], outline=GOLD + (ra,), width=2)
            od.ellipse([x - 14, y - 14, x + 14, y + 14], outline=GOLD + (int(180 * alpha),), width=2)
            od.ellipse([x - 6, y - 6, x + 6, y + 6], fill=GOLD + (ia,), outline=BG_INK + (ia,), width=2)
            tx, ty = x + 36, y - 92
            od.line([(x + 6, y - 6), (tx - 6, ty + 18)], fill=GOLD + (int(195 * alpha),), width=2)
            draw_text_soft(ov, (tx, ty - 14), "Typhoon Vamei · Dec 2001", font(INTER_B, 28), PAPER + (ia,), anchor="lm", shadow_alpha=235)
            draw_text_soft(ov, (tx, ty + 20), "1.5°N · 65 kt · turned north", font(INTER_B, 25), GOLD + (ia,), anchor="lm", shadow_alpha=235)
        if svis[0]:
            gx, gy = float(sx[0]), float(sy[0])
            od.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=PAPER + (ia,))
            od.line([(gx, gy + 5), (gx - 12, gy + 36)], fill=PAPER + (int(165 * alpha),), width=2)
            draw_text_soft(ov, (gx - 16, gy + 44), "Singapore", font(INTER_R, 24), PAPER + (ia,), anchor="rm", shadow_alpha=240)
        # Clean 0° equator tag pinned far left (zero overlap with Singapore or Vamei track!)
        epx, epy, evis = project_vec(cam, ll_to_vec(0.0, 100.0)[None, :])
        if evis[0]:
            draw_text_soft(ov, (68, float(epy[0]) - 26), "0° equator", font(INTER_B, 22), GOLD + (int(225 * alpha),), anchor="lm", shadow_alpha=230)

        return np.clip(img_f, 0.0, 255.0)

    def render_globe_scene(self, t, is_cover=False):
        cam = make_cam(*(CAM_KEYS[0][1:] if is_cover else cam_at(t)))
        img_f = self.render_globe(t, cam)
        dim_bg = 0.0
        if 15.6 <= t <= 29.8:
            dim_bg = ease5(min(1.0, (t - 15.6) / 0.7, (29.8 - t) / 0.7)) * 0.72
        elif 30.2 <= t <= 38.0:
            dim_bg = ease5(min(1.0, (t - 30.2) / 0.7, (38.0 - t) / 0.7)) * 0.68

        img_f = self.draw_tracks_and_comets(img_f, cam, t, base_opacity=0.94, comet_opacity=1.0, dim_others=dim_bg)

        band_a = 0.0 if is_cover else (ease5(min(1.0, (t - 7.5) / 0.8, (15.0 - t) / 0.7)) if 7.5 <= t <= 15.0 else 0.0)
        img_f = self.draw_equator_and_corridor(img_f, cam, t, eq_alpha=0.98, band_alpha=band_a)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if not is_cover and 30.1 <= t <= 38.1:
            va = ease5(min(1.0, (t - 30.1) / 0.55, (38.1 - t) / 0.55))
            img_f = self.draw_vamei_animated(img_f, ov, cam, t, alpha=va)

        frame = Image.fromarray(img_f.astype(np.uint8)).convert("RGBA")
        frame.alpha_composite(self.scrim)

        # Animated rotating Coriolis spirals drawn AFTER scrim/globe so razor crisp!
        if not is_cover and 15.5 <= t <= 30.0:
            ca = ease5(min(1.0, (t - 15.5) / 0.6, (30.0 - t) / 0.55))
            self.draw_coriolis_spirals(ov, cam, t, alpha=ca)

        # Top eyebrow + Gloock headline — crisp generous clearance above lifted globe!
        if is_cover or t < 4.25:
            ha = 1.0 if is_cover else (1.0 - ease5((t - 3.65) / 0.60))
            ia = int(255 * ha)
            # Survives 4:5 Feed crop (y=285..1635) AND 3:4 Grid crop (y=240..1680) with luxurious margin!
            draw_text_soft(ov, (W // 2, 260), "4,221 real storms  ·  1980–2026  ·  NOAA", font(INTER_R, 24), GOLD + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2, 340), "Every hurricane avoids", font(GLOOCK, 80), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 424), "this one line.", font(GLOOCK, 84), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 496), "Zero crossed the equator.", font(INTER_B, 33), COPPER_LIGHT + (ia,), shadow_alpha=205)
        else:
            ta = ease5((t - 3.95) / 0.55)
            ia = int(255 * ta)
            if t < 15.2:
                ey, hd = "1980–2026  ·  NOAA IBTrACS", "The empty stripe."
            elif t < 30.0:
                ey, hd = "Coriolis effect  ·  0° latitude", "No spin at zero."
            elif t < 38.0:
                ey, hd = "South China Sea  ·  December 2001", "The closest call."
            else:
                ey, hd = "North: rose  ·  South: blue", "Zero crossings."
            draw_text_soft(ov, (W // 2, 272), ey, font(INTER_R, 24), STONE + (ia,), shadow_alpha=175)
            draw_text_soft(ov, (W // 2, 356), hd, font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=200, blur=7)

        # Animated subtle roll-up counter during P2 — floats in PURE plum space below lifted globe!
        if not is_cover and 4.3 <= t <= 14.9:
            ra = ease5(min(1.0, (t - 4.3) / 0.5, (14.9 - t) / 0.5))
            u_cnt = ease_out3((t - 4.4) / 3.9)
            cnt_val = int(round(4221 * u_cnt))
            if t < 12.6:
                draw_text_soft(ov, (W // 2, 1398), f"{cnt_val:,}", font(GLOOCK, 78), GOLD + (int(255 * ra),), shadow_alpha=225)
                draw_text_soft(ov, (W // 2, 1454), "tropical storms tracked · 1980–2026", font(INTER_R, 23), STONE + (int(240 * ra),), shadow_alpha=200)
            else:
                za = ease5((t - 12.6) / 0.35) * ra
                draw_text_soft(ov, (W // 2, 1398), "0  crossed", font(GLOOCK, 78), GOLD + (int(255 * za),), shadow_alpha=225)
                draw_text_soft(ov, (W // 2, 1454), "just 0.18% of track points enter ±5°", font(INTER_R, 23), STONE + (int(240 * za),), shadow_alpha=200)

        # Clean ZERO-OVERLAP payoff stats tucked safely BELOW lifted globe (globe bottom ~y=1305!)
        if not is_cover and 38.2 <= t <= 44.3:
            sa = ease5(min(1.0, (t - 38.2) / 0.5, (44.3 - t) / 0.4))
            ia = int(255 * sa)
            od = ImageDraw.Draw(ov)
            od.line([(W // 2, 1344), (W // 2, 1444)], fill=STONE_DIM + (int(120 * sa),), width=2)
            # Subtle pulse pop on '0' at "Zero crossings" (~39.8s)
            z_pop = 1.0 + 0.08 * math.exp(-(((t - 40.3) / 0.45) ** 2))
            draw_text_soft(ov, (W // 2 - 220, 1378), "0", font(GLOOCK, int(92 * z_pop)), GOLD + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 - 220, 1438), "crossed the equator", font(INTER_R, 23), STONE + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2 + 220, 1378), "2,230", font(GLOOCK, 90), PAPER + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 + 220, 1438), "hurricane / typhoon strength", font(INTER_R, 23), STONE + (ia,), shadow_alpha=185)

        # Crisp voice-locked rich captions (inside Reels/Shorts safe band y=1510..1585!)
        if not is_cover:
            for a, b, lines in CAPTIONS:
                if a <= t <= b:
                    al = ease5(min(1.0, (t - a) / 0.28, (b - t) / 0.25))
                    cy_c, lh = 1544, 52
                    y0 = cy_c - (len(lines) - 1) * lh / 2.0
                    f_cap = font(INTER_B, 41)
                    for i, spans in enumerate(lines):
                        draw_rich_line(ov, W // 2, y0 + i * lh, spans, f_cap, alpha=al, shadow_alpha=235)
                    break

        # Consistent subtle brand chrome (warmsector.com visible throughout!)
        draw_text_soft(ov, (W // 2, 214), "warmsector.com", font(INTER_B, 25), STONE + (225,), shadow_alpha=155)
        ov.alpha_composite(self.wm_sm, (W // 2 - self.wm_sm.width // 2, 1698))
        draw_text_soft(ov, (W // 2, 1756), "NOAA IBTrACS v04r01 (1980–2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (195,), shadow_alpha=120)
        frame.alpha_composite(ov)
        return frame

    def render_close(self, t):
        assert self.print_close_src is not None
        lt = max(0.0, t - XF_START)
        a = ease5(lt / 0.85)
        frame = Image.new("RGBA", (W, H), BG_INK + (255,))
        ux, uy = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4))
        aura = np.exp(-(((ux) / 0.92) ** 2 + ((uy + 0.04) / 0.54) ** 2))
        ar = np.zeros((H // 4, W // 4, 4), dtype=np.uint8)
        ar[..., 0], ar[..., 1], ar[..., 2] = 178, 114, 112
        ar[..., 3] = np.clip(aura * 32.0 * a, 0, 255).astype(np.uint8)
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
        draw_text_soft(ov, (W // 2, 1756), "NOAA IBTrACS v04r01 (1980–2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (int(180 * a),), shadow_alpha=0)
        frame.alpha_composite(ov)
        return frame

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        if t < GLOBE_DUR:
            return Image.blend(self.render_globe_scene(t), self.render_close(t), ease5((t - XF_START) / (GLOBE_DUR - XF_START)))
        return self.render_close(t)


def run_check_only():
    w = EquatorWorld()
    out_cover = os.path.join(HERE, "cover-equator-v4.jpg")
    out_feed = os.path.join(HERE, "cover-equator-v4-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-equator-v4.jpg")

    cov = w.render_globe_scene(0.0, is_cover=True).convert("RGB")
    cov.save(out_cover, quality=94)
    # 4:5 Feed center crop verification (y=285..1635)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved cover & 4:5 feed crop:", out_cover, flush=True)

    ts = [0.6, 7.6, 13.8, 20.5, 25.6, 34.4, 40.4, 42.8, 48.0]
    lbs = [
        "0.6s · Hook + Comets",
        "7.6s · Pacific + ±5°",
        "13.8s · 0 crossed",
        "20.5s · Coriolis Spin",
        "25.6s · Zero spin at 0°",
        "34.4s · Vamei real track",
        "40.4s · Payoff 0 / 2,230",
        "42.8s · Share hook",
        "48.0s · A year of skies.",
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
        dr.rounded_rectangle([x + 8, y + 8, x + 260, y + 36], 6, fill=(12, 10, 20))
        dr.text((x + 15, y + 11), lb, font=lf, fill=PAPER)
    sheet.save(out_sheet, quality=92)
    print("Saved check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = EquatorWorld()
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
