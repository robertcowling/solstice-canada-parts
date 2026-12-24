"""render_antarctic.py: "Drop a Bottle Here. It Never Hits Land."
The Only Unbroken Loop on Earth — Antarctic Circumpolar Current (ACC).
1,496 real NOAA Global Drifter Program Southern Ocean buoys (2019-2023)
+ 1,132 Northern Hemisphere comparison buoys (2022) on the Warm Sector
Obsidian Plum & Copper-Ice 3D perspective Earth engine.

Dual mode:
  py marketing/instagram/antarctic-loop/render_antarctic.py --check-only
  python eq/render_shard.py --part i n out_dir   (20 free GitHub runners)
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
    DRIFT_PATH = os.path.join(DATA_DIR, "drifters.npz")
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
    DRIFT_PATH = os.path.join(HERE, "data/drifters.npz")
    FACTS_PATH = os.path.join(HERE, "data/facts.json")
    FONTS_DIR = os.path.join(ROOT, "studio/jobs/history/fonts/static")
    GLOOCK = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf")
    INTER_R = os.path.join(FONTS_DIR, "Inter-Regular.ttf")
    INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")
    WORDMARK = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
    PRINT_CLOSE_PATH = os.path.join(ROOT, "products/shop/skies-dusk-framed.jpg")

W, H, FPS = 1080, 1920, 30
GLOBE_DUR = 58.60
XF_START = 57.70
TOTAL_DUR = 66.00
N_GLOBE = int(round(GLOBE_DUR * FPS))
SUB = 16
SHIFT = 4

f32 = np.float32

# Signature Warm Sector Obsidian Plum & Copper-Ice Palette (from globe-reel-style skill)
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

# Verified hero NOAA buoy (idx=470, ID 300234065259010, 531.6 deg east, 47,374 km, 4.4 yrs!)
HERO_IDX = 470

# Dramatic South-Pole-up camera path — zero dead frames, lifted cleanly for stats!
# Each key: (t, center_lat, center_lon, dist, fov, scy)
# Voice-locked to exact Sulafat take1.wav (63.90s raw -> 66.00s mastered film!)
# P1:  0.08 ->  4.82  "Drop a bottle in this ocean — and it never has to hit land again."
# P2:  5.22 -> 18.02  "Nearly 1,500 real satellite-tracked buoys... clockwise unbroken ring..."
# P3: 18.42 -> 27.88  "Only current on Earth... >100x all rivers combined."
# P4: 28.32 -> 36.98  "Drake Passage: 500 miles between South America & Antarctica."
# P5: 37.42 -> 48.32  "This single real buoy rode it 4+ yrs, 1.5 laps, 29,400 mi..."
# P6: 48.76 -> 57.58  "Everywhere else, continents break the flow... Send this..."
# P7: 58.55 -> 63.91  "Every sunrise, storm, and season — warmsector.com."
CAM_KEYS = [
    (0.00, -82.0,  -45.0, 2.28, 36.0, 1085),  # Cover/Hook + Drop here beacon!
    (4.65, -83.0,  -22.0, 2.28, 36.0, 1070),  # Hold through hook line
    (6.90, -84.0,   20.0, 2.40, 37.5,  862),  # Lift cleanly for 1,496 buoys + clockwise ring!
    (17.80,-84.0,   92.0, 2.40, 37.5,  862),  # Hold lifted through full P2 ring reveal!
    (19.60,-82.0,  112.0, 2.40, 37.5,  862),  # Hold lifted through 173 Sv / 100+ rivers payoff!
    (27.50,-80.0,  142.0, 2.40, 37.5,  862),
    (30.00,-58.0,  -64.0, 1.56, 35.0,  980),  # Dramatic zoom into Drake Passage (500 mi gap!)
    (36.60,-58.5,  -60.0, 1.54, 35.0,  980),
    (39.00,-83.0,  -18.0, 2.40, 37.5,  862),  # Pull back to watch REAL hero buoy 1.48 laps!
    (47.90,-83.0,  102.0, 2.40, 37.5,  862),  # Hold lifted cleanly through 29,437 mi / 1.48 laps!
    (50.80, 26.0,  -42.0, 2.40, 37.5,  862),  # Dramatic swing north: broken Atlantic gyres!
    (58.80, 26.0,  -36.0, 2.42, 37.5,  862),
]

CAPTIONS = [
    (5.22, 10.10, [[("Nearly ", PAPER), ("1,500 real drifting buoys", ICE)], [("tracked by NOAA from space.", PAPER)]]),
    (10.25,18.08, [[("They all sweep clockwise into", PAPER)], [("one giant unbroken ring.", GOLD)]]),
    (18.42,23.90, [[("The only ocean current on Earth", PAPER)], [("that never hits a continent.", COPPER_LIGHT)]]),
    (24.08,27.95, [[("Moving ", PAPER), ("over 100 times", GOLD)], [("every river on Earth combined.", PAPER)]]),
    (28.32,37.05, [[("Held open by one ", PAPER), ("500-mile gap:", GOLD)], [("the Drake Passage.", PAPER)]]),
    (37.42,41.60, [[("This single buoy drifted", PAPER)], [("for more than ", PAPER), ("four years.", GOLD)]]),
    (41.72,48.35, [[("29,400 miles — ", GOLD), ("nearly 1.5 laps", PAPER)], [("without once hitting land.", PAPER)]]),
    (48.76,54.90, [[("Everywhere else, continents", PAPER)], [("break the flow.", COPPER_LIGHT)]]),
    (55.02,57.75, [[("Send this to someone", PAPER)], [("who'd never believe it.", GOLD)]]),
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
    # Keep screen-up stable near South Pole without pole-cross singularity!
    if center_lat < -70.0:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Rotate up smoothly with camera longitude so globe turns clockwise cleanly!
        ang = math.radians(center_lon)
        up_hint = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
    else:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = u * (1.0 + dist)
    F = -u
    R = np.cross(F, up_hint)
    rn = np.linalg.norm(R)
    if rn < 1e-6:
        R = np.cross(F, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        rn = np.linalg.norm(R)
    R /= rn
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


def draw_rich_line(ov, cx, cy, spans, fnt, alpha=1.0, shadow_alpha=235):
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


class AntarcticWorld:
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

        # Load ALL real NOAA Global Drifter Program buoy tracks!
        dr = np.load(DRIFT_PATH)
        raw_lat = dr["lat"].astype(np.float64)
        raw_lon = dr["lon"].astype(np.float64)
        raw_spd = dr["spd"].astype(np.float32)
        starts = dr["start"]
        ends = dr["end"]
        is_south = dr["is_south"]

        # Subsample every 3rd daily point for silky fast background rendering (~300K pts -> 120K crisp segments!)
        pts_la, pts_lo, pts_sp = [], [], []
        seg_a, seg_b, seg_s, seg_fast, seg_bin = [], [], [], [], []
        for bi in range(len(starts)):
            a, b = int(starts[bi]), int(ends[bi])
            step = 3 if b - a > 90 else 2
            sl_la = raw_lat[a:b:step]
            sl_lo = raw_lon[a:b:step]
            sl_sp = raw_spd[a:b:step]
            if len(sl_la) < 3:
                continue
            off = len(pts_la)
            pts_la.extend(sl_la.tolist())
            pts_lo.extend(sl_lo.tolist())
            pts_sp.extend(sl_sp.tolist())
            ia = np.arange(off, off + len(sl_la) - 1, dtype=np.int32)
            seg_a.append(ia)
            seg_b.append(ia + 1)
            seg_s.append(np.full(len(ia), bool(is_south[bi]), dtype=bool))
            seg_fast.append(sl_sp[:-1] >= 0.40)
            seg_bin.append(np.full(len(ia), bi % 14, dtype=np.int8))

        self.pt_lat = np.array(pts_la, dtype=np.float64)
        self.pt_lon = np.array(pts_lo, dtype=np.float64)
        la_r, lo_r = np.radians(self.pt_lat), np.radians(self.pt_lon)
        self.pt_vec = np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1)
        self.seg_a = np.concatenate(seg_a)
        self.seg_b = np.concatenate(seg_b)
        self.seg_s = np.concatenate(seg_s)
        self.seg_fast = np.concatenate(seg_fast)
        self.seg_bin = np.concatenate(seg_bin)
        # Drop any gap teleports (> ~10 deg chord)
        dv = np.linalg.norm(self.pt_vec[self.seg_a] - self.pt_vec[self.seg_b], axis=1)
        ok = dv < 0.18
        self.seg_a, self.seg_b, self.seg_s, self.seg_fast, self.seg_bin = (
            self.seg_a[ok], self.seg_b[ok], self.seg_s[ok], self.seg_fast[ok], self.seg_bin[ok]
        )

        # Build 190 LIVE gliding comet tracers riding REAL buoy trajectories (140 South ACC, 50 North!)
        rng = np.random.default_rng(2026)
        s_cands, n_cands = [], []
        for bi in range(len(starts)):
            a, b = int(starts[bi]), int(ends[bi])
            n_p = b - a
            if n_p < 60:
                continue
            mla = float(np.mean(raw_lat[a:b]))
            if is_south[bi] and -66.0 <= mla <= -40.0 and float(dr["cum_east"][bi]) > 35.0:
                s_cands.append(bi)
            elif (not is_south[bi]) and 15.0 <= mla <= 55.0:
                n_cands.append(bi)
        rng.shuffle(s_cands)
        rng.shuffle(n_cands)
        self.comets = []
        for bi in s_cands[:150] + n_cands[:45]:
            a, b = int(starts[bi]), int(ends[bi])
            st_sub = max(1, (b - a) // 160)
            la_c = np.radians(raw_lat[a:b:st_sub])
            lo_c = np.radians(raw_lon[a:b:st_sub])
            vc = np.stack([np.cos(la_c) * np.cos(lo_c), np.cos(la_c) * np.sin(lo_c), np.sin(la_c)], axis=-1)
            if len(vc) < 12 or np.max(np.linalg.norm(np.diff(vc, axis=0), axis=1)) > 0.16:
                continue
            self.comets.append({
                "vecs": vc,
                "is_s": bool(is_south[bi]),
                "phase": float(rng.uniform(0.0, 1.0)),
                "speed": float(rng.uniform(0.065, 0.130) * (1.28 if is_south[bi] else 0.72)),
                "tail": float(rng.uniform(0.18, 0.30)),
                "bright": float(rng.uniform(0.75, 1.05)),
            })

        # Exact FULL-RESOLUTION hero NOAA buoy (idx=470, ID 300234065259010, 1.48 laps, 47,374 km!)
        ha, hb = int(starts[HERO_IDX]), int(ends[HERO_IDX])
        h_la = np.radians(raw_lat[ha:hb])
        h_lo = np.radians(raw_lon[ha:hb])
        self.hero_vecs = np.stack([np.cos(h_la) * np.cos(h_lo), np.cos(h_la) * np.sin(h_lo), np.sin(h_la)], axis=-1)
        # Precompute cumulative km along hero track
        km = [0.0]
        for j in range(1, len(h_la)):
            dp = h_la[j] - h_la[j - 1]
            dl = ((float(raw_lon[ha + j]) - float(raw_lon[ha + j - 1]) + 180.0) % 360.0) - 180.0
            aa = math.sin(dp / 2) ** 2 + math.cos(h_la[j - 1]) * math.cos(h_la[j]) * math.sin(math.radians(dl) / 2) ** 2
            km.append(km[-1] + 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(aa))))
        self.hero_km = np.array(km, dtype=np.float32)

        # Drake Passage landmark endpoints (Cape Horn -> Antarctic Peninsula!)
        self.cape_horn = ll_to_vec(-55.98, -67.27)[None, :]
        self.ant_pen = ll_to_vec(-63.30, -58.80)[None, :]
        self.drake_mid = ll_to_vec(-59.50, -63.00)[None, :]

        # Subtle stars & film grain
        g = np.random.default_rng(1980)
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
        sky = (sky
               + air * np.array((0.40, 0.48, 0.86), f32) * 0.90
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
            pole_fade = np.clip((88.5 - np.abs(lat)) / 6.5, 0.0, 1.0)
            sh = (np.clip((gx * -0.56 + gy * -0.48) / 1600.0, -0.58, 0.68) * pole_fade)[..., None]

            lum_d = dy.mean(axis=-1, keepdims=True)
            g_col = np.clip(lum_d * 0.42 + dy * 0.58, 0.0, 1.0) ** 0.92
            land_rgb = (g_col * np.array((0.28, 0.30, 0.46), f32) * 0.72
                        + np.array((0.032, 0.028, 0.060), f32)) * (1.0 + sh * 0.65)
            # Sculpt Antarctica smoothly (blend out DEM pole-seam wedge inside lat < -74 deg!)
            ant_mask = np.clip((-61.0 - lat) / 8.0, 0.0, 1.0)[..., None]
            el_smooth = cv2.GaussianBlur(el, (0, 0), 9.0)
            pole_sm = np.clip((-72.0 - lat) / 14.0, 0.0, 1.0)
            el_use = el * (1.0 - pole_sm) + el_smooth * pole_sm
            el_norm = np.clip(el_use / 3600.0, 0.0, 1.0)[..., None]
            # Also fade hillshade cleanly across the polar cap (-74..-88)
            sh_ant = sh * np.clip((82.0 - np.abs(lat)) / 10.0, 0.0, 1.0)[..., None]
            ant_rgb = (np.array((0.10, 0.12, 0.22), f32)
                       + el_norm * np.array((0.18, 0.22, 0.36), f32)) * (1.0 + sh_ant * 0.55)
            land_rgb = land_rgb * (1.0 - 0.85 * ant_mask) + ant_rgb * (0.85 * ant_mask)

            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea_rgb = (np.array((0.044, 0.064, 0.162), f32) * (1.0 - 0.46 * dep)
                       + np.array((0.020, 0.032, 0.098), f32) * (0.46 * dep))

            # Subtle drifting glassy sea glint
            glint_lon = ((t * 5.0 + 40.0) % 360.0) - 180.0
            dlon = ((lon - glint_lon + 180.0) % 360.0) - 180.0
            glint = np.exp(-(((lat + 50.0) / 28.0) ** 2 + (dlon / 48.0) ** 2))[..., None]
            sea_rgb = sea_rgb + glint * np.array((0.032, 0.048, 0.092), f32)

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            gnd = gnd + cs * np.array((0.72, 0.74, 0.88), f32) * 0.38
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

    def draw_drifters_and_comets(self, img_f, cam, t, dim_bg=0.0):
        px, py, vis = project_vec(cam, self.pt_vec)
        va = vis[self.seg_a] & vis[self.seg_b]
        if np.any(va):
            ia = self.seg_a[va]
            ib = self.seg_b[va]
            is_s = self.seg_s[va]
            is_f = self.seg_fast[va]
            bins = self.seg_bin[va]

            x0 = np.round(px[ia] * SUB).astype(np.int32)
            y0 = np.round(py[ia] * SUB).astype(np.int32)
            x1 = np.round(px[ib] * SUB).astype(np.int32)
            y1 = np.round(py[ib] * SUB).astype(np.int32)
            on = ((x0 >= -20 * SUB) & (x0 <= (W + 20) * SUB) & (y0 >= -20 * SUB) & (y0 <= (H + 20) * SUB)
                  & (x1 >= -20 * SUB) & (x1 <= (W + 20) * SUB) & (y1 >= -20 * SUB) & (y1 <= (H + 20) * SUB))
            x0, y0, x1, y1, is_s, is_f, bins = x0[on], y0[on], x1[on], y1[on], is_s[on], is_f[on], bins[on]

            acc_s = np.zeros((H, W), dtype=np.float32)
            acc_sf = np.zeros((H, W), dtype=np.float32)
            acc_n = np.zeros((H, W), dtype=np.float32)
            layer = np.zeros((H, W), dtype=np.uint8)
            for b_i in range(14):
                ms = is_s & (~is_f) & (bins == b_i)
                if np.any(ms):
                    layer.fill(0)
                    segs = np.stack([np.stack([x0[ms], y0[ms]], axis=1), np.stack([x1[ms], y1[ms]], axis=1)], axis=1)
                    cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                    acc_s += layer.astype(np.float32) / 255.0
                msf = is_s & is_f & (bins == b_i)
                if np.any(msf):
                    layer.fill(0)
                    segs = np.stack([np.stack([x0[msf], y0[msf]], axis=1), np.stack([x1[msf], y1[msf]], axis=1)], axis=1)
                    cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                    acc_sf += layer.astype(np.float32) / 255.0
                mn = (~is_s) & (bins == b_i)
                if np.any(mn):
                    layer.fill(0)
                    segs = np.stack([np.stack([x0[mn], y0[mn]], axis=1), np.stack([x1[mn], y1[mn]], axis=1)], axis=1)
                    cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                    acc_n += layer.astype(np.float32) / 255.0

            # Silky tanh compression: deep cobalt -> glacial ice -> champagne-gold (ZERO white blowout!)
            ds = np.tanh(acc_s * 0.165) * 1.15
            df = np.tanh(acc_sf * 0.205) * 1.20
            dn = np.tanh(acc_n * 0.30) * 1.26
            gs = cv2.GaussianBlur(ds, (0, 0), 2.8)
            gf = cv2.GaussianBlur(df, (0, 0), 3.4)
            gn = cv2.GaussianBlur(dn, (0, 0), 3.0)

            rgb_s = (ds[..., None] ** 0.96 * np.array((56, 120, 224), f32) * 0.78
                     + gs[..., None] * np.array((46, 104, 206), f32) * 0.22
                     + df[..., None] ** 0.94 * np.array((148, 206, 255), f32) * 0.74
                     + np.clip(df - 0.45, 0.0, 1.0)[..., None] * np.array((244, 196, 128), f32) * 0.68
                     + gf[..., None] * np.array((102, 174, 248), f32) * 0.24)
            rgb_n = (dn[..., None] ** 0.94 * np.array((224, 106, 88), f32) * 0.88
                     + np.clip(dn - 0.40, 0.0, 1.0)[..., None] * np.array((248, 188, 124), f32) * 0.56
                     + gn[..., None] * np.array((206, 90, 74), f32) * 0.28)
            op = 0.96 * (1.0 - dim_bg * 0.65)
            img_f = img_f + (rgb_s + rgb_n) * op

        # Live gliding real buoy comet tracers!
        c_s = np.zeros((H, W), dtype=np.float32)
        c_n = np.zeros((H, W), dtype=np.float32)
        h_s = np.zeros((H, W), dtype=np.float32)
        h_n = np.zeros((H, W), dtype=np.float32)
        for cm in self.comets:
            vecs = cm["vecs"]
            nv = len(vecs)
            u_head = (cm["phase"] + t * cm["speed"]) % 1.0
            life = min(1.0, u_head / 0.10, (1.0 - u_head) / 0.12)
            if life <= 0.03:
                continue
            i0 = int(max(0.0, u_head - cm["tail"]) * (nv - 1))
            i1 = min(nv - 1, int(u_head * (nv - 1)) + 1)
            if i1 - i0 < 2:
                continue
            sx, sy, sv = project_vec(cam, vecs[i0:i1 + 1])
            if not np.all(sv):
                continue
            tgt = c_s if cm["is_s"] else c_n
            htgt = h_s if cm["is_s"] else h_n
            br = cm["bright"] * life * (1.0 - dim_bg * 0.65)
            ns = len(sx) - 1
            for j in range(ns):
                wf = (j + 1) / max(1, ns)
                p0 = (int(round(sx[j] * SUB)), int(round(sy[j] * SUB)))
                p1 = (int(round(sx[j + 1] * SUB)), int(round(sy[j + 1] * SUB)))
                if -20 * SUB <= p0[0] <= (W + 20) * SUB and -20 * SUB <= p0[1] <= (H + 20) * SUB:
                    cv2.line(tgt, p0, p1, float(br * (wf ** 1.8) * 0.90), 2 if wf > 0.6 else 1, cv2.LINE_AA, shift=SHIFT)
            hx, hy = int(round(sx[-1])), int(round(sy[-1]))
            if 4 <= hx < W - 4 and 4 <= hy < H - 4:
                cv2.circle(htgt, (hx, hy), 3, float(br * 1.1), -1, cv2.LINE_AA)

        comet_rgb = (
            (c_s + cv2.GaussianBlur(c_s, (0, 0), 2.2) * 0.72)[..., None] * np.array((156, 214, 255), f32) * 0.62
            + (h_s + cv2.GaussianBlur(h_s, (0, 0), 4.0) * 0.92)[..., None] * np.array((244, 224, 184), f32) * 0.74
            + (c_n + cv2.GaussianBlur(c_n, (0, 0), 2.2) * 0.72)[..., None] * np.array((240, 152, 108), f32) * 0.62
            + (h_n + cv2.GaussianBlur(h_n, (0, 0), 4.0) * 0.92)[..., None] * np.array((255, 224, 168), f32) * 0.74
        )
        return np.clip(img_f + comet_rgb, 0.0, 255.0)

    def draw_hero_buoy(self, img_f, ov, cam, t, alpha=1.0):
        """Traces REAL NOAA Buoy ID 300234065259010 (1.48 laps around Antarctica, 47,374 km!)."""
        if alpha <= 0.02:
            return img_f
        prog = ease_out3((t - 37.6) / 9.2)
        n_tot = len(self.hero_vecs)
        n_draw = max(2, int(round(prog * n_tot)))
        px, py, vis = project_vec(cam, self.hero_vecs[:n_draw])
        glow = np.zeros((H, W), dtype=np.float32)
        core = np.zeros((H, W), dtype=np.float32)
        seg = []
        for x, y, v in zip(px, py, vis):
            if v and -40 <= x <= W + 40 and 80 <= y <= H - 80:
                seg.append([int(round(x * SUB)), int(round(y * SUB))])
            else:
                if len(seg) > 1:
                    pts = np.array(seg, dtype=np.int32)
                    cv2.polylines(glow, [pts], False, alpha, 13, cv2.LINE_AA, shift=SHIFT)
                    cv2.polylines(core, [pts], False, alpha, 4, cv2.LINE_AA, shift=SHIFT)
                seg = []
        if len(seg) > 1:
            pts = np.array(seg, dtype=np.int32)
            cv2.polylines(glow, [pts], False, alpha, 13, cv2.LINE_AA, shift=SHIFT)
            cv2.polylines(core, [pts], False, alpha, 4, cv2.LINE_AA, shift=SHIFT)

        glow = cv2.GaussianBlur(glow, (0, 0), 5.5)
        img_f = img_f + (
            glow[..., None] * np.array((244, 178, 92), f32) * 0.90
            + core[..., None] * np.array((255, 238, 194), f32) * 1.15
        )
        # Pulsing head dot at live buoy position
        if vis[n_draw - 1]:
            hx, hy = float(px[n_draw - 1]), float(py[n_draw - 1])
            hd = np.zeros((H, W), dtype=np.float32)
            cv2.circle(hd, (int(round(hx)), int(round(hy))), 6, alpha, -1, cv2.LINE_AA)
            img_f = img_f + (hd + cv2.GaussianBlur(hd, (0, 0), 8.0) * 1.3)[..., None] * np.array((255, 238, 188), f32)
            od = ImageDraw.Draw(ov)
            rp = (t * 0.95) % 1.0
            rr = 12.0 + 44.0 * rp
            od.ellipse([hx - rr, hy - rr, hx + rr, hy + rr], outline=GOLD + (int((1 - rp) * 195 * alpha),), width=2)
            od.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], fill=GOLD + (int(255 * alpha),), outline=BG_INK + (int(255 * alpha),), width=2)

        # Rolling real distance odometer cleanly below lifted globe!
        km_now = float(self.hero_km[n_draw - 1])
        mi_now = km_now * 0.621371
        laps = km_now / 32805.0
        ia = int(255 * alpha)
        draw_text_soft(ov, (W // 2 - 210, 1384), f"{mi_now:,.0f} mi", font(GLOOCK, 68), GOLD + (ia,), shadow_alpha=225)
        draw_text_soft(ov, (W // 2 - 210, 1438), f"{km_now:,.0f} km drifted", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)
        draw_text_soft(ov, (W // 2 + 210, 1384), f"{min(laps, 1.48):.2f}", font(GLOOCK, 74), PAPER + (ia,), shadow_alpha=225)
        draw_text_soft(ov, (W // 2 + 210, 1438), "laps around Antarctica", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)
        return np.clip(img_f, 0.0, 255.0)

    def draw_drake_passage(self, ov, cam, t, alpha=1.0):
        if alpha <= 0.02:
            return
        cpx, cpy, cv_ = project_vec(cam, self.cape_horn)
        apx, apy, av_ = project_vec(cam, self.ant_pen)
        if not (cv_[0] and av_[0]):
            return
        x0, y0 = float(cpx[0]), float(cpy[0])
        x1, y1 = float(apx[0]), float(apy[0])
        od = ImageDraw.Draw(ov)
        ia = int(255 * alpha)
        # Subtle glowing copper-gold measurement span across Drake Passage
        od.line([(x0, y0), (x1, y1)], fill=GOLD + (int(220 * alpha),), width=4)
        for ex, ey in ((x0, y0), (x1, y1)):
            od.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=GOLD + (ia,), outline=BG_INK + (ia,), width=2)
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        # Subtle leader line right to the clean Drake Passage label
        od.line([(mx + 10, my), (mx + 132, my)], fill=GOLD + (int(160 * alpha),), width=2)
        draw_text_soft(ov, (mx + 144, my - 10), "Drake Passage", font(INTER_B, 32), PAPER + (ia,), anchor="lm", shadow_alpha=245)
        draw_text_soft(ov, (mx + 144, my + 26), "500 mi  ·  800 km gap", font(INTER_B, 25), GOLD + (ia,), anchor="lm", shadow_alpha=245)
        draw_text_soft(ov, (x0 - 24, y0 - 26), "Cape Horn", font(INTER_B, 24), PAPER + (ia,), anchor="rm", shadow_alpha=240)
        draw_text_soft(ov, (x1 - 24, y1 + 32), "Antarctic Peninsula", font(INTER_B, 24), PAPER + (ia,), anchor="rm", shadow_alpha=240)

    def render_globe_scene(self, t, is_cover=False):
        cam = make_cam(*(CAM_KEYS[0][1:] if is_cover else cam_at(t)))
        img_f = self.render_globe(t, cam)
        dim_bg = 0.0
        if not is_cover and 37.2 <= t <= 48.3:
            dim_bg = ease5(min(1.0, (t - 37.2) / 0.6, (48.3 - t) / 0.6)) * 0.68
        img_f = self.draw_drifters_and_comets(img_f, cam, t, dim_bg=dim_bg)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if not is_cover and 37.3 <= t <= 48.4:
            ha = ease5(min(1.0, (t - 37.3) / 0.5, (48.4 - t) / 0.5))
            img_f = self.draw_hero_buoy(img_f, ov, cam, t, alpha=ha)

        frame = Image.fromarray(img_f.astype(np.uint8)).convert("RGBA")
        frame.alpha_composite(self.scrim)

        if not is_cover and 29.0 <= t <= 37.0:
            da = ease5(min(1.0, (t - 29.0) / 0.55, (37.0 - t) / 0.55))
            self.draw_drake_passage(ov, cam, t, alpha=da)

        # Elegant hook beacon (NO clipart bottle!) at real hero buoy drop point (-54.8S, -34.4W)
        if is_cover or t < 4.95:
            ba = 1.0 if is_cover else (1.0 - ease5((t - 4.15) / 0.80))
            bpx, bpy, bvis = project_vec(cam, self.hero_vecs[0:1])
            if bvis[0]:
                bx, by = float(bpx[0]), float(bpy[0])
                od = ImageDraw.Draw(ov)
                ia_b = int(255 * ba)
                if not is_cover:
                    rp = (t * 0.95) % 1.0
                    rr = 14.0 + 48.0 * rp
                    od.ellipse([bx - rr, by - rr, bx + rr, by + rr], outline=GOLD + (int((1.0 - rp) * 200 * ba),), width=3)
                else:
                    od.ellipse([bx - 30, by - 30, bx + 30, by + 30], outline=GOLD + (int(115 * ba),), width=2)
                od.ellipse([bx - 16, by - 16, bx + 16, by + 16], outline=GOLD + (int(205 * ba),), width=2)
                od.ellipse([bx - 7, by - 7, bx + 7, by + 7], fill=GOLD + (ia_b,), outline=BG_INK + (ia_b,), width=2)
                # High-contrast label tucked cleanly BELOW beacon over dark calm Southern Ocean
                draw_text_soft(ov, (bx, by + 48), "Drop here", font(INTER_B, 27), GOLD + (ia_b,), anchor="mm", shadow_alpha=248, blur=8)

        # Cover / Frame 0 ultra-strong hook! (4:5 Feed & 3:4 Grid safe!)
        if is_cover or t < 5.15:
            ha = 1.0 if is_cover else (1.0 - ease5((t - 4.50) / 0.65))
            ia = int(255 * ha)
            draw_text_soft(ov, (W // 2, 260), "1,496 real NOAA ocean buoys  ·  2019–2023", font(INTER_R, 24), GOLD + (ia,), shadow_alpha=185)
            draw_text_soft(ov, (W // 2, 340), "Drop a bottle here.", font(GLOOCK, 82), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 424), "It never hits land.", font(GLOOCK, 84), PAPER + (ia,), shadow_alpha=215, blur=8)
            draw_text_soft(ov, (W // 2, 496), "One unbroken loop around Earth.", font(INTER_B, 33), COPPER_LIGHT + (ia,), shadow_alpha=205)
        else:
            ta = ease5((t - 4.85) / 0.55)
            ia = int(255 * ta)
            if t < 18.2:
                ey, hd = "Southern Ocean  ·  NOAA Global Drifter Program", "The endless ring."
            elif t < 28.1:
                ey, hd = "Antarctic Circumpolar Current", "100 times every river."
            elif t < 37.2:
                ey, hd = "Between Cape Horn & Antarctica", "One 500-mile gap."
            elif t < 48.5:
                ey, hd = "NOAA Buoy 300234065259010  ·  2019–2023", "1.5 laps. Zero land."
            else:
                ey, hd = "North Atlantic comparison  ·  2022", "Everywhere else stops."
            draw_text_soft(ov, (W // 2, 268), ey, font(INTER_R, 24), STONE + (ia,), shadow_alpha=180)
            draw_text_soft(ov, (W // 2, 354), hd, font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=205, blur=7)

        # Clean lifted-globe stats for P2 (1,496 buoys) and P3 (173 Sv / 100+ rivers)
        if not is_cover and 6.9 <= t <= 17.8:
            ra = ease5(min(1.0, (t - 6.9) / 0.5, (17.8 - t) / 0.45))
            cnt = int(round(1496 * ease_out3((t - 6.9) / 3.1)))
            draw_text_soft(ov, (W // 2, 1384), f"{cnt:,} buoys", font(GLOOCK, 74), ICE_CORE + (int(255 * ra),), shadow_alpha=225)
            draw_text_soft(ov, (W // 2, 1440), "swept clockwise around Antarctica", font(INTER_R, 23), STONE + (int(240 * ra),), shadow_alpha=195)
        elif not is_cover and 18.5 <= t <= 27.5:
            sa = ease5(min(1.0, (t - 18.5) / 0.5, (27.5 - t) / 0.45))
            ia = int(255 * sa)
            od = ImageDraw.Draw(ov)
            od.line([(W // 2, 1344), (W // 2, 1444)], fill=STONE_DIM + (int(120 * sa),), width=2)
            draw_text_soft(ov, (W // 2 - 215, 1380), "173 Sv", font(GLOOCK, 78), GOLD + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 - 215, 1438), "cDrake measured flow", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)
            draw_text_soft(ov, (W // 2 + 215, 1380), "100+", font(GLOOCK, 78), PAPER + (ia,), shadow_alpha=225)
            draw_text_soft(ov, (W // 2 + 215, 1438), "times all rivers on Earth", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)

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

        draw_text_soft(ov, (W // 2, 214), "warmsector.com", font(INTER_B, 25), STONE + (225,), shadow_alpha=155)
        ov.alpha_composite(self.wm_sm, (W // 2 - self.wm_sm.width // 2, 1698))
        draw_text_soft(ov, (W // 2, 1756), "NOAA Global Drifter Program (2019–2023)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (195,), shadow_alpha=120)
        frame.alpha_composite(ov)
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
        draw_text_soft(ov, (W // 2, 1756), "NOAA Global Drifter Program (2019–2023)  ·  NASA Blue & Black Marble", font(INTER_R, 17), STONE_DIM + (int(180 * a),), shadow_alpha=0)
        frame.alpha_composite(ov)
        return frame

    def render_frame(self, t):
        if RUNNER_MODE or t < XF_START:
            return self.render_globe_scene(t)
        return self.render_close(t + 0.45)


def run_check_only():
    w = AntarcticWorld()
    out_cover = os.path.join(HERE, "cover-antarctic-v1.jpg")
    out_feed = os.path.join(HERE, "cover-antarctic-v1-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-antarctic-v1.jpg")

    cov = w.render_globe_scene(0.0, is_cover=True).convert("RGB")
    cov.save(out_cover, quality=94)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved cover & 4:5 feed crop:", out_cover, flush=True)

    ts = [0.6, 8.8, 12.6, 19.6, 27.5, 36.8, 39.2, 44.5, 49.5]
    lbs = [
        "0.6s · Hook + Ring",
        "8.8s · 1,496 buoys",
        "12.6s · Unbroken ring",
        "19.6s · 173 Sv / 100×",
        "27.5s · Drake Passage",
        "36.8s · Hero buoy 1.2×",
        "39.2s · 1.48 laps",
        "44.5s · North contrast",
        "49.5s · A year of skies.",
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
        dr.rounded_rectangle([x + 8, y + 8, x + 265, y + 36], 6, fill=(12, 10, 20))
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

    w = AntarcticWorld()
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
