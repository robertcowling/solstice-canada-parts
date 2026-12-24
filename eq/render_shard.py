"""render_equator_v6.py: Refined 5-chapter cinematic edition of
"Every Hurricane Avoids This One Line." (4,221 real NOAA IBTrACS tracks, 1980-2026).

Major upgrades over v4:
1. Liquid-smooth hurricane animations:
   - True arc-length-parameterized CubicSpline upsampling (160 pts) for 210 live comet tracers
   - Continuous fractional u_head / u_tail slicing (ZERO discrete waypoint stepping!)
   - Continuous subpixel bilinear splatting for ALL comet heads + Vamei eye
   - Smooth 1980 -> 2026 chronological reveal wave across Act 2
2. Genuine visual variation across 5 distinct global chapters (zero dizzying whip-pans!):
   - Act 1 (0.00-4.20s):  WPac / Indonesia / Australia hook (full rose+cobalt tapestry)
   - Act 2 (4.20-15.20s): Smooth dip -> Americas / Atlantic / Caribbean / East Pacific!
                          (Viewers see Hurricanes stopping dead above Brazil + ±5° corridor!)
   - Act 3 (15.20-30.10s): Smooth dip -> Sculptural dark-indigo Open Pacific Coriolis stage
                          (tracks dimmed to 0.22, latitude graticules ON, fluid vortices!)
   - Act 4 (30.10-38.00s): Smooth dip -> Macro chiaroscuro Singapore & Typhoon Vamei (1.5°N)
                          (cubic-spline golden track + live rotating mini CCW vortex on head!)
   - Act 5 (38.00-44.40s): Smooth pullback -> Twin-hemisphere Indian Ocean mandala finale (0 / 2,230)
   - Act 6 (44.10-52.00s): Silky dip-to-plum -> "A year of skies." gallery close
3. Choreographed 2x-supersampled living Coriolis vortex physics:
   - 5 tapered logarithmic cloud-rainband arms + 3 bold sweeping arrowheads
   - 80 orbiting luminous wind-parcel particles spiraling inward continuously
   - Voice-locked wind-up (15.5-18.8s) -> N spotlight -> S spotlight -> flat straight 0° flow!
"""
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import CubicSpline

Image.MAX_IMAGE_PIXELS = None

HERE = os.path.dirname(os.path.abspath(__file__))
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
GLOBE_DUR = 45.0
XF_START = 44.10
TOTAL_DUR = 52.00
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
ROSE_BRIGHT = (244, 156, 134)
ICE = (158, 210, 255)
ICE_CORE = (214, 236, 255)

VAMEI_IDX = 1965
VAMEI_PEAK_LAT = 1.5
VAMEI_PEAK_LON = 104.4
SG_LAT = 1.35
SG_LON = 103.82

# Dip-to-plum chapter cuts (zero dizzying whip-pans, crisp BBC Earth / Apple TV pacing!)
CHAPTER_DIPS = [
    (4.02, 0.28),    # Act 1 (WPac Hook) -> Act 2 (Americas / Atlantic / E. Pacific!)
    (15.22, 0.28),   # Act 2 (Atlantic)  -> Act 3 (Dark Open-Pacific Coriolis Stage!)
    (30.08, 0.26),   # Act 3 (Physics)   -> Act 4 (Macro Singapore / Typhoon Vamei!)
]

# Chapter-local camera keys (continuous smooth calm drifts inside each chapter!)
def cam_at(t):
    if t < 4.02:
        # Act 1: Iconic WPac / Indonesia / Australia (massive hook, generous cover clearance)
        u = ease5(t / 4.02)
        return (2.5, 122.0 + 9.0 * u, 2.24, 36.0, 1085.0 - 15.0 * u)
    elif t < 15.22:
        # Act 2: Fresh Americas / Atlantic / Caribbean -> East Pacific! Lifted cleanly above 4,221 / 0 crossed!
        u = ease5((t - 4.02) / 11.20)
        return (4.0, -56.0 - 26.0 * u, 2.40, 37.5, 850.0)
    elif t < 30.08:
        # Act 3: Sculptural dark-indigo Open Pacific Coriolis Physics Stage!
        u = ease5((t - 15.22) / 14.86)
        return (0.0, 166.0 - 6.0 * u, 2.16, 36.0, 945.0)
    elif t < 37.90:
        # Act 4: Macro chiaroscuro push-in on Singapore & Typhoon Vamei (1.5°N)
        u = ease5((t - 30.08) / 7.82)
        return (2.6, 104.2 - 5.2 * u, 1.48 - 0.05 * u, 35.0, 968.0)
    else:
        # Act 5: Smooth calm pullback west into twin-hemisphere Indian Ocean mandala (100°E -> 73°E)
        u = ease5((t - 37.90) / 2.60)
        u2 = ease5((t - 40.50) / 4.60) if t > 40.50 else 0.0
        la = 2.6 * (1.0 - u) + 2.0 * u
        lo = (99.0 * (1.0 - u) + 76.0 * u) - 5.0 * u2
        dist = 1.43 * (1.0 - u) + 2.40 * u + 0.02 * u2
        fov = 35.0 * (1.0 - u) + 37.5 * u
        scy = 968.0 * (1.0 - u) + 860.0 * u
        return (la, lo, dist, fov, scy)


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


def build_smooth_sphere_spline(vecs_raw, n_out=160):
    """Arc-length-parameterized CubicSpline on unit sphere -> silky constant-speed gliding!"""
    diffs = np.linalg.norm(np.diff(vecs_raw, axis=0), axis=1)
    # Remove duplicate consecutive points cleanly
    keep = np.concatenate([[True], diffs > 1e-5])
    vr = vecs_raw[keep]
    if len(vr) < 4:
        return None
    d = np.linalg.norm(np.diff(vr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    s /= s[-1]
    u_fine = np.linspace(0.0, 1.0, n_out)
    cs = CubicSpline(s, vr, axis=0, bc_type="natural")
    out = cs(u_fine)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def interp_frac_vec(vecs, u):
    """Exact continuous floating-point interpolation along dense unit-sphere spline."""
    u = min(max(u, 0.0), 1.0)
    nv = len(vecs)
    pos = u * (nv - 1)
    i0 = min(nv - 2, int(pos))
    frac = pos - i0
    v = vecs[i0] * (1.0 - frac) + vecs[i0 + 1] * frac
    return v / (np.linalg.norm(v) + 1e-12)


def splat_subpixel(buf, fx, fy, val):
    """Mathematically exact continuous bilinear subpixel energy splat (ZERO pixel-grid hopping!)."""
    if fx < 1.0 or fx >= W - 2.0 or fy < 1.0 or fy >= H - 2.0:
        return
    ix = int(math.floor(fx))
    iy = int(math.floor(fy))
    dx = fx - ix
    dy = fy - iy
    buf[iy, ix] += val * (1.0 - dx) * (1.0 - dy)
    buf[iy, ix + 1] += val * dx * (1.0 - dy)
    buf[iy + 1, ix] += val * (1.0 - dx) * dy
    buf[iy + 1, ix + 1] += val * dx * dy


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


class EquatorWorldV6:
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
        self.tr_start = tr["start"]
        self.tr_end = tr["end"]
        self.tr_peak = tr["peak"]
        self.tr_season = tr["season"]

        seg_a, seg_b, seg_north, seg_bin, seg_year = [], [], [], [], []
        for s_i in range(len(self.tr_start)):
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            if b - a < 2:
                continue
            ia = np.arange(a, b - 1)
            seg_a.append(ia)
            seg_b.append(ia + 1)
            seg_north.append(self.tr_lat[ia] >= 0.0)
            seg_bin.append(np.full(len(ia), s_i % 14, dtype=np.int8))
            seg_year.append(np.full(len(ia), int(self.tr_season[s_i]), dtype=np.int16))
        self.seg_a = np.concatenate(seg_a)
        self.seg_b = np.concatenate(seg_b)
        self.seg_north = np.concatenate(seg_north)
        self.seg_bin = np.concatenate(seg_bin)
        self.seg_year = np.concatenate(seg_year)
        dv = np.linalg.norm(self.tr_vec[self.seg_a] - self.tr_vec[self.seg_b], axis=1)
        ok = dv < 0.16
        self.seg_a = self.seg_a[ok]
        self.seg_b = self.seg_b[ok]
        self.seg_north = self.seg_north[ok]
        self.seg_bin = self.seg_bin[ok]
        self.seg_year = self.seg_year[ok]

        # Build 210 globally balanced SILKY CUBIC-SPLINE storm comets (Atlantic, EPac, WPac, NIO, SIO, Aus!)
        rng = np.random.default_rng(2026)
        buckets = {"atl_epac": [], "wpac_nio": [], "south": []}
        for s_i in range(len(self.tr_start)):
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            if b - a < 18 or b - a > 95 or self.tr_peak[s_i] < 64:
                continue
            lats = self.tr_lat[a:b]
            lons = self.tr_lon[a:b]
            if np.max(np.abs(np.diff(lats))) > 4.8:
                continue
            if np.max(np.linalg.norm(np.diff(self.tr_vec[a:b], axis=0), axis=1)) > 0.115:
                continue
            if abs(lats[0]) > 24.0:
                continue
            if lats.mean() < 0:
                buckets["south"].append((s_i, False))
            elif -145.0 <= lons.mean() <= -10.0:
                buckets["atl_epac"].append((s_i, True))
            else:
                buckets["wpac_nio"].append((s_i, True))

        for k in buckets:
            rng.shuffle(buckets[k])
        chosen = buckets["atl_epac"][:65] + buckets["wpac_nio"][:75] + buckets["south"][:80]

        self.comets = []
        for s_i, is_n in chosen:
            a, b = int(self.tr_start[s_i]), int(self.tr_end[s_i])
            spl = build_smooth_sphere_spline(self.tr_vec[a:b], n_out=160)
            if spl is None:
                continue
            self.comets.append({
                "vecs": spl,
                "is_n": is_n,
                "phase": float(rng.uniform(0.0, 1.0)),
                "speed": float(rng.uniform(0.090, 0.145)),
                "tail": float(rng.uniform(0.20, 0.34)),
                "bright": float(rng.uniform(0.80, 1.08)),
            })

        # Seeded orbiting wind-parcel particles for the two 2x-supersampled Coriolis vortices!
        vrng = np.random.default_rng(777)
        self.vortex_particles = []
        for _ in range(84):
            self.vortex_particles.append((
                float(vrng.uniform(0.0, 1.0)),           # radial lifecycle phase (0=outer -> 1=eyewall)
                float(vrng.uniform(0.0, 2.0 * math.pi)), # starting azimuth angle
                float(vrng.uniform(0.20, 0.34)),         # inward speed (cycles/sec)
                float(vrng.uniform(1.8, 3.6)),           # particle visual radius @ 2x
                float(vrng.uniform(0.55, 1.0)),          # brightness factor
            ))

        # True CubicSpline Typhoon Vamei (Dec 2001, idx=1965)
        va, vb = int(self.tr_start[VAMEI_IDX]), int(self.tr_end[VAMEI_IDX])
        self.vamei_vecs = build_smooth_sphere_spline(self.tr_vec[va:vb], n_out=180)
        self.vamei_peak_vec = ll_to_vec(VAMEI_PEAK_LAT, VAMEI_PEAK_LON)[None, :]
        self.sg_vec = ll_to_vec(SG_LAT, SG_LON)[None, :]

        # Stars + ultra-subtle film grain
        g = np.random.default_rng(1980)
        sv = g.normal(size=(5200, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.pareto(2.4, 5200) * 0.14 + 0.04
        self.grain = (np.random.default_rng(2026).standard_normal((H, W)).astype(f32) * 0.0075)[..., None]

        # Precompute unit-sphere parallels: 0°, ±5°, ±15°, ±30°
        lons = np.linspace(-180.0, 180.0, 720)
        lo_r = np.radians(lons)
        self.eq_lons = lons
        self.eq_vecs = self._par_vecs(0.0, lo_r)
        self.p5_vecs = self._par_vecs(5.0, lo_r)
        self.m5_vecs = self._par_vecs(-5.0, lo_r)
        self.grat_vecs = [self._par_vecs(lat, lo_r) for lat in (-30.0, -15.0, 15.0, 30.0)]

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

    @staticmethod
    def _par_vecs(lat_deg, lo_r):
        la = math.radians(lat_deg)
        return np.stack([math.cos(la) * np.cos(lo_r), math.cos(la) * np.sin(lo_r),
                         np.full_like(lo_r, math.sin(la))], axis=-1)

    def render_globe(self, t, cam, eq_dark_boost=1.0):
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

            # Subtle ±5° forbidden corridor darkening
            eq_band = np.exp(-((lat / 4.4) ** 2))[..., None]
            dk = 0.28 * eq_dark_boost
            sea_rgb = sea_rgb * (1.0 - dk * eq_band) + np.array((0.015, 0.012, 0.030), f32) * (dk * eq_band)

            # Slow drifting glassy specular glint across ocean
            glint_lon = ((t * 4.2 + 115.0) % 360.0) - 180.0
            dlon = ((lon - glint_lon + 180.0) % 360.0) - 180.0
            glint = np.exp(-((lat / 24.0) ** 2 + (dlon / 42.0) ** 2))[..., None]
            sea_rgb = sea_rgb + glint * np.array((0.036, 0.050, 0.098), f32)

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            gnd = gnd + cs * np.array((0.68, 0.66, 0.78), f32) * 0.34
            bl = cv2.GaussianBlur(lt, (0, 0), 2.6)[..., None]
            city_boost = 0.96 if (30.0 <= t <= 38.0) else 0.78
            gnd = gnd + (lt[..., None] * np.array((1.28, 0.92, 0.48), f32)
                         + bl * np.array((0.52, 0.30, 0.12), f32)) * city_boost * ld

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

    def draw_tracks_and_comets(self, img_f, cam, t, base_opacity=0.94, comet_opacity=1.0, max_year=2027, boost_n=1.0, boost_s=1.0):
        """Subpixel anti-aliased ALL 4,221 tracks + 210 CONTINUOUS FRACTIONAL CubicSpline comets!"""
        px, py, vis = project_vec(cam, self.tr_vec)
        va = vis[self.seg_a] & vis[self.seg_b] & (self.seg_year <= max_year)
        if np.any(va) and base_opacity > 0.01:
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

            dn = np.tanh(acc_n * 0.145) * 1.22
            ds = np.tanh(acc_s * 0.195) * 1.28
            gn = cv2.GaussianBlur(dn, (0, 0), 3.2)
            gs = cv2.GaussianBlur(ds, (0, 0), 3.2)

            rgb_n = (dn[..., None] ** 0.96 * np.array((214, 96, 82), f32) * 0.78
                     + np.clip(dn - 0.45, 0.0, 1.0)[..., None] * np.array((246, 178, 110), f32) * 0.56
                     + gn[..., None] * np.array((198, 86, 70), f32) * 0.24) * boost_n
            rgb_s = (ds[..., None] ** 0.94 * np.array((66, 122, 224), f32) * 0.80
                     + np.clip(ds - 0.48, 0.0, 1.0)[..., None] * np.array((156, 212, 255), f32) * 0.46
                     + gs[..., None] * np.array((56, 108, 212), f32) * 0.24) * boost_s
            img_f = img_f + (rgb_n + rgb_s) * base_opacity

        # Silky continuous fractional spline comets + exact subpixel bilinear head splats!
        if comet_opacity > 0.02:
            c_n = np.zeros((H, W), dtype=np.float32)
            c_s = np.zeros((H, W), dtype=np.float32)
            head_n = np.zeros((H, W), dtype=np.float32)
            head_s = np.zeros((H, W), dtype=np.float32)
            n_samp_tail = 26  # Smooth continuous samples per visible comet tail!
            us_rel = np.linspace(0.0, 1.0, n_samp_tail)

            for cm in self.comets:
                vecs = cm["vecs"]
                u_head = (cm["phase"] + t * cm["speed"]) % 1.0
                life_fade = ease5(min(1.0, u_head / 0.10, (1.0 - u_head) / 0.14))
                if life_fade <= 0.02:
                    continue
                u0 = max(0.0, u_head - cm["tail"])
                if u_head - u0 < 0.015:
                    continue
                # Sample EXACT continuous positions along arc-length CubicSpline (ZERO stepping!)
                u_pts = u0 + (u_head - u0) * us_rel
                sub_v = np.stack([interp_frac_vec(vecs, float(u)) for u in u_pts], axis=0)
                sx, sy, sv = project_vec(cam, sub_v)
                if not np.all(sv):
                    continue
                # Quick bounds reject
                if sx[-1] < -20 or sx[-1] > W + 20 or sy[-1] < -20 or sy[-1] > H + 20:
                    continue
                is_n = cm["is_n"]
                tgt = c_n if is_n else c_s
                htgt = head_n if is_n else head_s
                h_boost = boost_n if is_n else boost_s
                br = cm["bright"] * life_fade * comet_opacity * h_boost
                for j in range(n_samp_tail - 1):
                    wf = (j + 1) / (n_samp_tail - 1)
                    val = float(br * (wf ** 1.85) * 0.92)
                    p0 = (int(round(sx[j] * SUB)), int(round(sy[j] * SUB)))
                    p1 = (int(round(sx[j + 1] * SUB)), int(round(sy[j + 1] * SUB)))
                    cv2.line(tgt, p0, p1, val, 2 if wf > 0.62 else 1, cv2.LINE_AA, shift=SHIFT)
                # True continuous subpixel bilinear splat for head!
                splat_subpixel(htgt, float(sx[-1]), float(sy[-1]), float(br * 2.15))

            hn_g = cv2.GaussianBlur(head_n, (0, 0), 2.5)
            hn_w = cv2.GaussianBlur(head_n, (0, 0), 7.5)
            hs_g = cv2.GaussianBlur(head_s, (0, 0), 2.5)
            hs_w = cv2.GaussianBlur(head_s, (0, 0), 7.5)
            tn_g = cv2.GaussianBlur(c_n, (0, 0), 2.0)
            ts_g = cv2.GaussianBlur(c_s, (0, 0), 2.0)
            comet_rgb = (
                (c_n + tn_g * 0.72)[..., None] * np.array((238, 152, 108), f32) * 0.62
                + (hn_g * 1.65 + hn_w * 0.75)[..., None] * np.array((255, 224, 168), f32) * 0.98
                + (c_s + ts_g * 0.72)[..., None] * np.array((116, 190, 255), f32) * 0.64
                + (hs_g * 1.65 + hs_w * 0.75)[..., None] * np.array((214, 240, 255), f32) * 0.98
            )
            img_f = img_f + comet_rgb

        return np.clip(img_f, 0.0, 255.0)

    def draw_equator_and_guides(self, img_f, cam, t, eq_alpha=1.0, band_alpha=0.0, grat_alpha=0.0):
        """Burnished copper-gold 0° equator + smooth pulse + optional ±5° guides + subtle physics graticules."""
        if grat_alpha > 0.02:
            gl = np.zeros((H, W), dtype=np.float32)
            for gvecs in self.grat_vecs:
                gx, gy, gv = project_vec(cam, gvecs)
                for idx in range(0, len(gx) - 1, 2):
                    if gv[idx] and gv[idx + 1] and -40 <= gx[idx] <= W + 40 and 160 <= gy[idx] <= H - 160:
                        cv2.line(gl, (int(round(gx[idx] * SUB)), int(round(gy[idx] * SUB))),
                                 (int(round(gx[idx + 1] * SUB)), int(round(gy[idx + 1] * SUB))),
                                 grat_alpha * 0.24, 1, cv2.LINE_AA, shift=SHIFT)
            img_f = img_f + gl[..., None] * np.array((180, 178, 212), f32)

        px, py, vis = project_vec(cam, self.eq_vecs)
        eq_glow = np.zeros((H, W), dtype=np.float32)
        eq_core = np.zeros((H, W), dtype=np.float32)
        eq_pulse = np.zeros((H, W), dtype=np.float32)
        pulse_lon = ((t * 38.0 + 75.0) % 360.0) - 180.0

        seg, seg_w = [], []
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
                                 band_alpha * 0.68, 1, cv2.LINE_AA, shift=SHIFT)
            img_f = img_f + dash_layer[..., None] * np.array((240, 212, 168), f32)

        return np.clip(img_f, 0.0, 255.0)

    def _render_vortex_sprite(self, t, sign, col_main, col_hi, wind_up=1.0, size_px=340):
        """2x-supersampled living cyclone fluid vortex (5 tapered spiral rainbands + 84 spiraling wind particles!)."""
        ss = size_px * 2  # 2x supersampling -> liquid-smooth anti-aliasing!
        half = ss / 2.0
        r_outer = (size_px * 0.42) * 2.0 * (0.35 + 0.65 * wind_up)
        r_eye = 22.0 + 6.0 * math.sin(t * 3.4)
        rot0 = t * (1.28 + 0.45 * wind_up) * sign

        # Float canvas for silky additive blending, then tone to RGBA
        lum = np.zeros((ss, ss), dtype=np.float32)
        core = np.zeros((ss, ss), dtype=np.float32)

        # 3 bold silky hero spiral cloud-rainband arms + 3 soft feeder arcs (same exact pitch!)
        pitch = 1.95
        n_arms = 6
        n_seg = 44
        for arm in range(n_arms):
            base_a = rot0 + arm * (2.0 * math.pi / n_arms)
            is_hero = (arm % 2 == 0)
            arm_gain = 1.0 if is_hero else 0.42
            pts_x, pts_y = [], []
            for k in range(n_seg):
                u = k / (n_seg - 1)  # 0=outer misty tail, 1=tight bright eyewall
                r = r_eye + (r_outer - r_eye) * ((1.0 - u) ** 0.88)
                ang = base_a + sign * (-pitch * u)
                pts_x.append(half + r * math.cos(ang))
                pts_y.append(half - r * math.sin(ang))
            for k in range(n_seg - 1):
                u = (k + 0.5) / (n_seg - 1)
                env = math.sin(math.pi * (u ** 0.70)) ** 0.88
                thick = max(3, int(round((4.0 + 18.0 * env) * (0.55 + 0.45 * wind_up)))) if is_hero else max(2, int(round(6.0 * env)))
                p0 = (int(round(pts_x[k] * SUB)), int(round(pts_y[k] * SUB)))
                p1 = (int(round(pts_x[k + 1] * SUB)), int(round(pts_y[k + 1] * SUB)))
                cv2.line(lum, p0, p1, float(env * arm_gain * 0.92), thick, cv2.LINE_AA, shift=SHIFT)
                if is_hero:
                    cv2.line(core, p0, p1, float(env * 0.76), max(2, thick // 3), cv2.LINE_AA, shift=SHIFT)

            # Bold crisp directional chevron arrowhead pointing smoothly along spin direction!
            if is_hero and wind_up > 0.35:
                idx_a = int(n_seg * 0.24)
                tx, ty = pts_x[idx_a + 2], pts_y[idx_a + 2]
                px_, py_ = pts_x[idx_a], pts_y[idx_a]
                dx, dy = tx - px_, ty - py_
                ln = math.hypot(dx, dy) + 1e-6
                ux, uy = dx / ln, dy / ln
                nx, ny = -uy, ux
                ah = 30.0 * wind_up
                aw = 17.0 * wind_up
                tri = np.array([
                    [tx + ux * 12.0, ty + uy * 12.0],
                    [tx - ux * ah + nx * aw, ty - uy * ah + ny * aw],
                    [tx - ux * ah * 0.62, ty - uy * ah * 0.62],
                    [tx - ux * ah - nx * aw, ty - uy * ah - ny * aw],
                ], dtype=np.int32)
                cv2.fillConvexPoly(core, tri, 1.05, cv2.LINE_AA)

        # 64 silky wind-parcel streaks strictly FOLLOWING the exact same logarithmic spiral pitch!
        for ph, ang0, spd, prad, pbr in self.vortex_particles[:64]:
            u = (ph + t * spd) % 1.0
            fade_p = math.sin(math.pi * u) ** 0.85 * wind_up
            if fade_p < 0.08:
                continue
            r = r_eye + 10.0 + (r_outer * 1.04 - r_eye) * ((1.0 - u) ** 0.88)
            ang = ang0 + sign * (t * 0.85 - pitch * u)
            u_prev = max(0.0, u - 0.055)
            r_p = r_eye + 10.0 + (r_outer * 1.04 - r_eye) * ((1.0 - u_prev) ** 0.88)
            a_p = ang0 + sign * (t * 0.85 - pitch * u_prev)
            x0, y0 = half + r_p * math.cos(a_p), half - r_p * math.sin(a_p)
            x1, y1 = half + r * math.cos(ang), half - r * math.sin(ang)
            cv2.line(lum, (int(round(x0 * SUB)), int(round(y0 * SUB))),
                     (int(round(x1 * SUB)), int(round(y1 * SUB))),
                     float(fade_p * pbr * 0.62), max(2, int(round(prad * 1.15))), cv2.LINE_AA, shift=SHIFT)

        # Calm breathing eyewall ring + bright micro center dot
        cv2.circle(lum, (int(half), int(half)), int(r_eye + 16), 0.45 * wind_up, 6, cv2.LINE_AA)
        cv2.circle(core, (int(half), int(half)), int(r_eye), 0.92 * wind_up, 5, cv2.LINE_AA)
        cv2.circle(core, (int(half), int(half)), 5, 1.0, -1, cv2.LINE_AA)

        lum_g = cv2.GaussianBlur(lum, (0, 0), 16.0)
        core_g = cv2.GaussianBlur(core, (0, 0), 4.5)

        rgb = (
            np.clip(lum * 0.68 + lum_g * 0.95, 0.0, 1.2)[..., None] * np.array(col_main, f32)
            + np.clip(core * 0.72 + core_g * 0.45, 0.0, 1.05)[..., None] * np.array(col_hi, f32)
        )
        # Soft radial feathered dark-plum backdrop behind vortex so it reads clearly over ocean
        ux_g, uy_g = np.meshgrid(np.linspace(-1.0, 1.0, ss), np.linspace(-1.0, 1.0, ss))
        bk_a = np.exp(-((ux_g * ux_g + uy_g * uy_g) / 0.36)) * 0.42
        a_ch = np.clip(np.maximum(bk_a, (lum * 0.55 + core * 0.90 + lum_g * 0.38) * 0.95), 0.0, 1.0)
        rgba = np.zeros((ss, ss, 4), dtype=np.uint8)
        # Blend subtle dark backing into RGB where luminance is low
        out_rgb = np.clip((1.0 - np.clip(lum * 0.5 + core * 0.8, 0.0, 1.0))[..., None] * np.array((14, 10, 24), f32) + rgb, 0.0, 255.0)
        rgba[..., :3] = out_rgb.astype(np.uint8)
        rgba[..., 3] = (a_ch * 255.0).astype(np.uint8)

        # Downsample 2x -> 1x with slight 0.93 perspective squash so vortex sits naturally on curved Earth!
        out_h = int(round(size_px * 0.93))
        return Image.fromarray(rgba).resize((size_px, out_h), Image.LANCZOS)

    def draw_coriolis_stage(self, ov, cam, t, alpha=1.0):
        """Choreographed Coriolis Physics Stage: wind-up -> N spotlight -> S spotlight -> flat straight 0° flow!"""
        if alpha <= 0.02:
            return
        # Choreographed wind-up & vocal spotlights locked to Sulafat P3!
        wind_up = ease_out3((t - 15.35) / 2.6)
        n_spot = 1.0
        s_spot = 1.0
        if 19.0 <= t < 21.7:
            k = ease5(min(1.0, (t - 19.0) / 0.35, (21.7 - t) / 0.30))
            n_spot = 1.0 + 0.12 * k
            s_spot = 1.0 - 0.55 * k
        elif 21.7 <= t < 23.6:
            k = ease5(min(1.0, (t - 21.7) / 0.30, (23.6 - t) / 0.30))
            s_spot = 1.0 + 0.12 * k
            n_spot = 1.0 - 0.55 * k

        configs = [
            (21.0, 162.5, +1.0, (226, 108, 86), (255, 214, 152), "Counter-clockwise", "NORTH", -166, n_spot),
            (-21.0, 162.5, -1.0, (64, 144, 244), (178, 224, 255), "Clockwise", "SOUTH", +168, s_spot),
        ]
        for clat, clon, sign, col_main, col_hi, label, hem, dy_lbl, spot in configs:
            px, py, vis = project_vec(cam, ll_to_vec(clat, clon)[None, :])
            if not vis[0]:
                continue
            cx, cy = float(px[0]), float(py[0])
            sp = self._render_vortex_sprite(t, sign, col_main, col_hi, wind_up=wind_up, size_px=316)
            eff_a = alpha * min(1.0, spot)
            if eff_a < 0.995:
                a_ch = sp.getchannel("A").point(lambda v: int(v * eff_a))
                sp.putalpha(a_ch)
            ov.alpha_composite(sp, (int(round(cx - sp.width / 2)), int(round(cy - sp.height / 2))))
            lbl_col = GOLD if sign > 0 else ICE_CORE
            draw_text_soft(ov, (cx, cy + dy_lbl), f"{hem}  ·  {label}",
                           font(INTER_B, 30), lbl_col + (int(255 * eff_a),), shadow_alpha=248, blur=8)

        # Delicate straight horizontal flow dashes + collapsing ring on 0° equator (zero torque -> NO swirl!)
        if t >= 23.2:
            za = ease5(min(1.0, (t - 23.2) / 0.50, (29.95 - t) / 0.45))
            epx, epy, evis = project_vec(cam, ll_to_vec(0.0, 162.5)[None, :])
            if evis[0]:
                ex, ey = float(epx[0]), float(epy[0])
                od = ImageDraw.Draw(ov)
                # 3 parallel non-curving equatorial flow ribbons drifting smoothly west->east
                flow_off = (t * 92.0) % 64.0
                for row_dy in (-18.0, 0.0, 18.0):
                    for k in range(-5, 6):
                        sx0 = ex + k * 64.0 + flow_off - 32.0
                        sx1 = sx0 + 30.0
                        dist_f = abs((sx0 + sx1) * 0.5 - ex) / 310.0
                        ra = max(0.0, 1.0 - dist_f * dist_f) * 185.0 * za
                        if ra > 6:
                            od.line([(sx0, ey + row_dy), (sx1, ey + row_dy)],
                                    fill=GOLD + (int(ra),), width=2)
                # Subtle collapsing dotted ring illustrating "spin drops to zero"
                c_phase = (t * 0.55) % 1.0
                rr = 48.0 * (1.0 - c_phase) + 6.0
                ca = int((1.0 - c_phase) * 165 * za)
                od.ellipse([ex - rr, ey - rr * 0.45, ex + rr, ey + rr * 0.45], outline=GOLD + (ca,), width=2)
                draw_text_soft(ov, (ex, ey - 46), "0°  ·  Zero spinning force  ·  No swirl",
                               font(INTER_B, 27), GOLD + (int(250 * za),), shadow_alpha=245, blur=8)

    def draw_vamei_animated(self, img_f, ov, cam, t, alpha=1.0):
        """Traces cubic-spline-smoothed real Typhoon Vamei (Dec 2001) + live mini CCW vortex on its head!"""
        if alpha <= 0.02:
            return img_f
        prog = ease_out3((t - 30.35) / 4.8)
        n_tot = len(self.vamei_vecs)
        u_end = max(0.02, prog)
        n_draw = max(2, int(u_end * (n_tot - 1)) + 1)
        pts_v = self.vamei_vecs[:n_draw]
        px, py, vis = project_vec(cam, pts_v)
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
            # Continuous subpixel moving head dot + mini rotating CCW vortex halo right on Vamei's eye!
            hv = interp_frac_vec(self.vamei_vecs, u_end)[None, :]
            hx, hy, hvis = project_vec(cam, hv)
            if hvis[0]:
                head = np.zeros((H, W), dtype=np.float32)
                splat_subpixel(head, float(hx[0]), float(hy[0]), alpha * 3.8)
                hg = cv2.GaussianBlur(head, (0, 0), 7.5)
                img_f = img_f + (head + hg * 1.6)[..., None] * np.array((255, 236, 186), f32)
                mv = self._render_vortex_sprite(t * 1.35, +1.0, (240, 148, 86), (255, 228, 156), wind_up=0.78, size_px=92)
                mv.putalpha(mv.getchannel("A").point(lambda v: int(v * alpha * 0.85)))
                ov.alpha_composite(mv, (int(round(float(hx[0]) - mv.width / 2)), int(round(float(hy[0]) - mv.height / 2))))

        vx, vy, vvis = project_vec(cam, self.vamei_peak_vec)
        sx, sy, svis = project_vec(cam, self.sg_vec)
        od = ImageDraw.Draw(ov)
        ia = int(255 * alpha)
        if vvis[0]:
            x, y = float(vx[0]), float(vy[0])
            rp = (t * 0.9) % 1.0
            rr = 14.0 + 52.0 * rp
            ra = int((1.0 - rp) * 195 * alpha)
            od.ellipse([x - rr, y - rr, x + rr, y + rr], outline=GOLD + (ra,), width=2)
            od.ellipse([x - 14, y - 14, x + 14, y + 14], outline=GOLD + (int(180 * alpha),), width=2)
            od.ellipse([x - 6, y - 6, x + 6, y + 6], fill=GOLD + (ia,), outline=BG_INK + (ia,), width=2)
            tx, ty = x + 36, y - 94
            od.line([(x + 6, y - 6), (tx - 6, ty + 18)], fill=GOLD + (int(195 * alpha),), width=2)
            draw_text_soft(ov, (tx, ty - 14), "Typhoon Vamei · Dec 2001", font(INTER_B, 28), PAPER + (ia,), anchor="lm", shadow_alpha=240)
            draw_text_soft(ov, (tx, ty + 20), "1.5°N · 65 kt · turned north", font(INTER_B, 25), GOLD + (ia,), anchor="lm", shadow_alpha=240)
        if svis[0]:
            gx, gy = float(sx[0]), float(sy[0])
            od.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=PAPER + (ia,))
            od.line([(gx, gy + 5), (gx - 12, gy + 36)], fill=PAPER + (int(165 * alpha),), width=2)
            draw_text_soft(ov, (gx - 16, gy + 44), "Singapore", font(INTER_R, 24), PAPER + (ia,), anchor="rm", shadow_alpha=240)

        # Clean left-side latitude ruler ticks (0°, 2°N, 5°N) for scale clarity!
        for rlat, rlbl, rcol in [(0.0, "0° equator", GOLD), (5.0, "5°N", STONE)]:
            _, epy, evis = project_vec(cam, ll_to_vec(rlat, 98.0)[None, :])
            if evis[0]:
                draw_text_soft(ov, (68, float(epy[0]) - 24), rlbl, font(INTER_B, 22), rcol + (int(225 * alpha),), anchor="lm", shadow_alpha=235)

        return np.clip(img_f, 0.0, 255.0)

    def render_globe_scene(self, t, is_cover=False):
        cam = make_cam(*(cam_at(0.0) if is_cover else cam_at(t)))

        # Act-specific visual treatment & mood variation!
        max_yr = 2027
        base_op = 0.94
        comet_op = 1.0
        grat_a = 0.0
        band_a = 0.0
        eq_dark = 1.0
        boost_n = 1.0
        boost_s = 1.0

        if not is_cover:
            if 4.02 <= t < 15.22:
                # Act 2 (Americas / Atlantic): chronological wave 1980 -> 2026 + ±5° corridor!
                max_yr = int(1980 + 47 * ease_out3((t - 4.30) / 5.4))
                band_a = ease5(min(1.0, (t - 7.8) / 0.7, (15.1 - t) / 0.5)) if t >= 7.8 else 0.0
                eq_dark = 1.15
                boost_n = 1.08
            elif 15.22 <= t < 30.08:
                # Act 3 (Dark Open-Pacific Physics Stage): dimmed tracks + latitude graticules ON!
                base_op = 0.24
                comet_op = 0.30
                grat_a = ease5(min(1.0, (t - 15.5) / 0.6, (29.9 - t) / 0.5))
                eq_dark = 1.25
            elif 30.08 <= t < 37.90:
                # Act 4 (Macro Singapore / Vamei chiaroscuro)
                base_op = 0.22
                comet_op = 0.28
                band_a = ease5(min(1.0, (t - 30.5) / 0.6, (37.7 - t) / 0.5)) * 0.55
            elif t >= 37.90:
                # Act 5 (Indian Ocean finale): blaze back to 100% symmetry!
                up = ease5((t - 37.90) / 1.3)
                base_op = 0.24 + 0.72 * up
                comet_op = 0.30 + 0.70 * up
                eq_dark = 1.20

        img_f = self.render_globe(t, cam, eq_dark_boost=eq_dark)
        img_f = self.draw_tracks_and_comets(img_f, cam, t, base_opacity=base_op, comet_opacity=comet_op,
                                            max_year=max_yr, boost_n=boost_n, boost_s=boost_s)
        img_f = self.draw_equator_and_guides(img_f, cam, t, eq_alpha=0.98, band_alpha=band_a, grat_alpha=grat_a)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if not is_cover and 30.08 <= t <= 37.95:
            va = ease5(min(1.0, (t - 30.18) / 0.50, (37.85 - t) / 0.45))
            img_f = self.draw_vamei_animated(img_f, ov, cam, t, alpha=va)

        frame = Image.fromarray(img_f.astype(np.uint8)).convert("RGBA")
        frame.alpha_composite(self.scrim)

        # Subtle basin name pins during Act 2 ("Hurricanes, typhoons, and cyclones")
        if not is_cover and 8.8 <= t <= 13.0:
            ba = ease5(min(1.0, (t - 8.8) / 0.45, (13.0 - t) / 0.45))
            for blt, blo, btxt, bcol in [
                (16.0, -47.0, "Atlantic hurricanes", COPPER_LIGHT),
                (13.0, -104.0, "East Pacific", GOLD),
                (-16.0, -162.0, "South Pacific", ICE),
            ]:
                bx, by, bvis = project_vec(cam, ll_to_vec(blt, blo)[None, :])
                if bvis[0] and 110 <= bx[0] <= W - 110:
                    draw_text_soft(ov, (float(bx[0]), float(by[0])), btxt, font(INTER_B, 26),
                                   bcol + (int(245 * ba),), shadow_alpha=248, blur=8)

        # 2x-supersampled Coriolis vortex physics stage (Act 3)
        if not is_cover and 15.22 <= t < 30.08:
            ca = ease5(min(1.0, (t - 15.42) / 0.48, (29.95 - t) / 0.42))
            self.draw_coriolis_stage(ov, cam, t, alpha=ca)

        # Headlines & eyebrows
        if is_cover or t < 4.02:
            ha = 1.0 if is_cover else (1.0 - ease5((t - 3.60) / 0.38))
            ia = int(255 * ha)
            draw_text_soft(ov, (W // 2, 260), "4,221 real storms  ·  1980–2026  ·  NOAA", font(INTER_R, 24), GOLD + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2, 340), "Every hurricane avoids", font(GLOOCK, 80), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 424), "this one line.", font(GLOOCK, 84), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 496), "Zero crossed the equator.", font(INTER_B, 33), COPPER_LIGHT + (ia,), shadow_alpha=205)
        else:
            if t < 15.22:
                ey, hd = "Atlantic & Pacific  ·  1980–2026", "The empty stripe."
                ta = ease5((t - 4.18) / 0.45)
            elif t < 30.08:
                ey, hd = "Coriolis effect  ·  0° latitude", "No spin at zero."
                ta = ease5((t - 15.38) / 0.45)
            elif t < 37.90:
                ey, hd = "South China Sea  ·  December 2001", "The closest call."
                ta = ease5((t - 30.22) / 0.45)
            else:
                ey, hd = "Indian Ocean  ·  North vs South", "Zero crossings."
                ta = ease5((t - 38.05) / 0.50)
            ia = int(255 * ta)
            draw_text_soft(ov, (W // 2, 272), ey, font(INTER_R, 24), STONE + (ia,), shadow_alpha=175)
            draw_text_soft(ov, (W // 2, 356), hd, font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=200, blur=7)

        # Act 2 roll-up counter & 0 crossed payoff in pure plum space below lifted Atlantic globe!
        if not is_cover and 4.30 <= t <= 15.05:
            ra = ease5(min(1.0, (t - 4.30) / 0.45, (15.05 - t) / 0.35))
            u_cnt = ease_out3((t - 4.40) / 4.2)
            cnt_val = int(round(4221 * u_cnt))
            if t < 12.6:
                yr_now = min(2026, int(1980 + 46 * ease_out3((t - 4.30) / 5.4)))
                draw_text_soft(ov, (W // 2, 1398), f"{cnt_val:,}", font(GLOOCK, 78), GOLD + (int(255 * ra),), shadow_alpha=225)
                draw_text_soft(ov, (W // 2, 1454), f"tropical storms tracked  ·  1980–{yr_now}", font(INTER_R, 23), STONE + (int(240 * ra),), shadow_alpha=200)
            else:
                za = ease5((t - 12.6) / 0.30) * ra
                draw_text_soft(ov, (W // 2, 1398), "0  crossed", font(GLOOCK, 78), GOLD + (int(255 * za),), shadow_alpha=225)
                draw_text_soft(ov, (W // 2, 1454), "just 0.18% of track points enter ±5°", font(INTER_R, 23), STONE + (int(240 * za),), shadow_alpha=200)

        # Act 5 Indian Ocean hero payoff stats
        if not is_cover and 38.6 <= t <= 44.3:
            sa = ease5(min(1.0, (t - 38.6) / 0.5, (44.3 - t) / 0.4))
            ia = int(255 * sa)
            od = ImageDraw.Draw(ov)
            od.line([(W // 2, 1344), (W // 2, 1444)], fill=STONE_DIM + (int(120 * sa),), width=2)
            z_pop = 1.0 + 0.08 * math.exp(-(((t - 40.3) / 0.45) ** 2))
            draw_text_soft(ov, (W // 2 - 220, 1378), "0", font(GLOOCK, int(92 * z_pop)), GOLD + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 - 220, 1438), "crossed the equator", font(INTER_R, 23), STONE + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2 + 220, 1378), "2,230", font(GLOOCK, 90), PAPER + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 + 220, 1438), "hurricane / typhoon strength", font(INTER_R, 23), STONE + (ia,), shadow_alpha=185)

        if not is_cover:
            for a, b, lines in CAPTIONS:
                if a <= t <= b:
                    al = ease5(min(1.0, (t - a) / 0.25, (b - t) / 0.24))
                    cy_c, lh = 1544, 52
                    y0 = cy_c - (len(lines) - 1) * lh / 2.0
                    f_cap = font(INTER_B, 41)
                    for i, spans in enumerate(lines):
                        draw_rich_line(ov, W // 2, y0 + i * lh, spans, f_cap, alpha=al, shadow_alpha=235)
                    break

        draw_text_soft(ov, (W // 2, 214), "warmsector.com", font(INTER_B, 25), STONE + (225,), shadow_alpha=155)
        ov.alpha_composite(self.wm_sm, (W // 2 - self.wm_sm.width // 2, 1698))
        draw_text_soft(ov, (W // 2, 1756), "NOAA IBTrACS v04r01 (1980–2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (195,), shadow_alpha=120)
        frame.alpha_composite(ov)

        # Silky dip-to-plum mask across chapter cuts (ZERO whip-pan nausea!)
        if not is_cover:
            for ct, half_d in CHAPTER_DIPS:
                d = abs(t - ct)
                if d < half_d:
                    blk = 1.0 - ease5(d / half_d)
                    dip = Image.new("RGBA", (W, H), BG_INK + (int(round(255 * blk)),))
                    frame.alpha_composite(dip)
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
        draw_text_soft(ov, (W // 2, 1756), "NOAA IBTrACS v04r01 (1980–2026)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (int(180 * a),), shadow_alpha=0)
        frame.alpha_composite(ov)
        return frame

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        return self.render_close(t + 0.45)


def run_check_only():
    w = EquatorWorldV6()
    out_cover = os.path.join(HERE, "cover-equator-v6.jpg")
    out_feed = os.path.join(HERE, "cover-equator-v6-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-equator-v6.jpg")

    cov = w.render_globe_scene(0.0, is_cover=True).convert("RGB")
    cov.save(out_cover, quality=94)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved v6 cover & 4:5 crop:", out_cover, flush=True)

    ts = [0.6, 7.6, 11.2, 13.8, 20.4, 22.6, 26.2, 34.4, 41.2]
    lbs = [
        "0.6s · Act 1 WPac",
        "7.6s · Act 2 Atlantic!",
        "11.2s · Basin labels",
        "13.8s · 0 crossed",
        "20.4s · N Vortex spot",
        "22.6s · S Vortex spot",
        "26.2s · 0° flat flow!",
        "34.4s · Vamei + mini eye",
        "41.2s · Act 5 Indian Oc",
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
    print("Saved v6 9-frame check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = EquatorWorldV6()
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
