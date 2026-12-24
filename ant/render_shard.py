"""render_antarctic_v5.py: Museum-grade v5 luxury edition of
"Drop a Bottle Here. It Never Hits Land." (Antarctic Circumpolar Current).

Upgrades over v4:
1. 3-tier REAL NOAA speed palette (sapphire eddies -> cerulean-ice ACC -> molten amber-gold jets)
   across BOTH the 1,496 anti-aliased buoy tracks AND the 190 live gliding comet tracers!
2. Observatory-grade Antarctica: sculpted slate-pearl relief (pole-pinch-free), moonlit inner
   ice-shelf rim glow, delicate polar graticules (60°S / 70°S / 80°S), subtle 90°S crosshair tick!
3. Animated rotating clockwise circulation arcs sweeping gently along the Southern Ocean halo (P2).
4. Precision Drake Passage serif caliper bracket + glowing golden funnel glow through 500-mi gap (P4).
5. Time-graded Hero Buoy 300234065259010 ribbon (rose-copper 2019 -> molten gold 2021 -> champagne 2023)
   so Lap 1 and Lap 2 visually separate — plus live year milestones (2019, 2021, 2022, 360° lap, 2023)!
6. Elevated North Atlantic contrast beat: glowing amber coastlines + subtle clockwise gyre-block arc.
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

HERO_IDX = 470
# Real verified day indices along Hero Buoy 300234065259010 (Aug 2019 -> Dec 2023)
HERO_MILESTONES = [
    (0,    "2019",    (226, 128, 108)),
    (505,  "2021",    (244, 186, 116)),
    (870,  "2022",    (248, 214, 148)),
    (1106, "360° lap",(255, 236, 188)),
    (1571, "2023",    (255, 244, 220)),
]

# Exact voice-locked camera keyframes (locked to take1.wav!)
CAM_KEYS = [
    (0.00, -82.0,  -45.0, 2.28, 36.0, 1085),
    (4.65, -83.0,  -22.0, 2.28, 36.0, 1070),
    (6.90, -84.0,   20.0, 2.40, 37.5,  862),
    (17.80,-84.0,   92.0, 2.40, 37.5,  862),
    (19.60,-82.0,  112.0, 2.40, 37.5,  862),
    (27.50,-80.0,  142.0, 2.40, 37.5,  862),
    (30.00,-58.0,  -64.0, 1.56, 35.0,  980),
    (36.60,-58.5,  -60.0, 1.54, 35.0,  980),
    (39.00,-83.0,  -18.0, 2.40, 37.5,  862),
    (47.90,-83.0,  102.0, 2.40, 37.5,  862),
    (50.80, 26.0,  -42.0, 2.40, 37.5,  862),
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
    if center_lat < -70.0:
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


def lerp_rgb(c0, c1, u):
    u = min(max(u, 0.0), 1.0)
    return (c0[0] + (c1[0] - c0[0]) * u,
            c0[1] + (c1[1] - c0[1]) * u,
            c0[2] + (c1[2] - c0[2]) * u)


class AntarcticWorldV5:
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
        # Soft inner moonlit ice-shelf rim inside Antarctica coastline!
        inner_blur = cv2.GaussianBlur(self.land, (0, 0), 5.0)
        self.inner_rim = np.clip((0.92 - inner_blur) * self.land * 2.2, 0.0, 1.0)

        dr = np.load(DRIFT_PATH)
        raw_lat = dr["lat"].astype(np.float64)
        raw_lon = dr["lon"].astype(np.float64)
        raw_spd = dr["spd"].astype(np.float32)
        starts, ends, is_south = dr["start"], dr["end"], dr["is_south"]

        # 3-tier REAL speed bins tuned to NOAA percentiles (0: <0.25, 1: 0.25-0.46, 2: >=0.46 m/s golden jets!)
        pts_la, pts_lo = [], []
        seg_a, seg_b, seg_s, seg_tier, seg_bin = [], [], [], [], []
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
            ia = np.arange(off, off + len(sl_la) - 1, dtype=np.int32)
            seg_a.append(ia)
            seg_b.append(ia + 1)
            seg_s.append(np.full(len(ia), bool(is_south[bi]), dtype=bool))
            tier = np.where(sl_sp[:-1] >= 0.45, 2, np.where(sl_sp[:-1] >= 0.24, 1, 0)).astype(np.int8)
            seg_tier.append(tier)
            seg_bin.append(np.full(len(ia), bi % 14, dtype=np.int8))

        self.pt_lat = np.array(pts_la, dtype=np.float64)
        self.pt_lon = np.array(pts_lo, dtype=np.float64)
        la_r, lo_r = np.radians(self.pt_lat), np.radians(self.pt_lon)
        self.pt_vec = np.stack([np.cos(la_r) * np.cos(lo_r), np.cos(la_r) * np.sin(lo_r), np.sin(la_r)], axis=-1)
        self.seg_a = np.concatenate(seg_a)
        self.seg_b = np.concatenate(seg_b)
        self.seg_s = np.concatenate(seg_s)
        self.seg_tier = np.concatenate(seg_tier)
        self.seg_bin = np.concatenate(seg_bin)
        dv = np.linalg.norm(self.pt_vec[self.seg_a] - self.pt_vec[self.seg_b], axis=1)
        ok = dv < 0.18
        self.seg_a, self.seg_b, self.seg_s, self.seg_tier, self.seg_bin = (
            self.seg_a[ok], self.seg_b[ok], self.seg_s[ok], self.seg_tier[ok], self.seg_bin[ok]
        )

        # 190 live speed-matched comet tracers riding REAL NOAA buoys!
        rng = np.random.default_rng(2026)
        s_cands, n_cands = [], []
        for bi in range(len(starts)):
            a, b = int(starts[bi]), int(ends[bi])
            if b - a < 60:
                continue
            mla = float(np.mean(raw_lat[a:b]))
            if is_south[bi] and -66.0 <= mla <= -40.0 and float(dr["cum_east"][bi]) > 35.0:
                s_cands.append(bi)
            elif (not is_south[bi]) and 15.0 <= mla <= 55.0:
                n_cands.append(bi)
        rng.shuffle(s_cands)
        rng.shuffle(n_cands)
        self.comets = []
        for bi in s_cands[:155] + n_cands[:45]:
            a, b = int(starts[bi]), int(ends[bi])
            st_sub = max(1, (b - a) // 160)
            la_c = np.radians(raw_lat[a:b:st_sub])
            lo_c = np.radians(raw_lon[a:b:st_sub])
            sp_c = float(np.mean(raw_spd[a:b]))
            vc = np.stack([np.cos(la_c) * np.cos(lo_c), np.cos(la_c) * np.sin(lo_c), np.sin(la_c)], axis=-1)
            if len(vc) < 12 or np.max(np.linalg.norm(np.diff(vc, axis=0), axis=1)) > 0.16:
                continue
            self.comets.append({
                "vecs": vc,
                "is_s": bool(is_south[bi]),
                "is_jet": bool(sp_c >= 0.36),
                "phase": float(rng.uniform(0.0, 1.0)),
                "speed": float(rng.uniform(0.068, 0.135) * (1.28 if is_south[bi] else 0.72)),
                "tail": float(rng.uniform(0.18, 0.31)),
                "bright": float(rng.uniform(0.75, 1.05)),
            })

        # Full-resolution Hero Buoy 300234065259010 (idx=470, 1,572 daily fixes!)
        ha, hb = int(starts[HERO_IDX]), int(ends[HERO_IDX])
        h_la = np.radians(raw_lat[ha:hb])
        h_lo = np.radians(raw_lon[ha:hb])
        self.hero_vecs = np.stack([np.cos(h_la) * np.cos(h_lo), np.cos(h_la) * np.sin(h_lo), np.sin(h_la)], axis=-1)
        km = [0.0]
        for j in range(1, len(h_la)):
            dp = h_la[j] - h_la[j - 1]
            dl = ((float(raw_lon[ha + j]) - float(raw_lon[ha + j - 1]) + 180.0) % 360.0) - 180.0
            aa = math.sin(dp / 2) ** 2 + math.cos(h_la[j - 1]) * math.cos(h_la[j]) * math.sin(math.radians(dl) / 2) ** 2
            km.append(km[-1] + 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(aa))))
        self.hero_km = np.array(km, dtype=np.float32)

        # Delicate observatory polar graticule parallels (-60, -70, -80) & meridians
        lons = np.linspace(-180.0, 180.0, 360)
        lo_r = np.radians(lons)
        self.grat_rings = []
        for gl in (-60.0, -70.0, -80.0):
            lr = math.radians(gl)
            self.grat_rings.append((gl, np.stack([math.cos(lr) * np.cos(lo_r), math.cos(lr) * np.sin(lo_r), np.full_like(lo_r, math.sin(lr))], axis=-1)))
        self.south_pole = ll_to_vec(-90.0, 0.0)[None, :]

        # Subtle clockwise circulation flow-arc radius (-52 deg!)
        self.flow_lat = math.radians(-52.5)

        # Drake Passage endpoints & funnel curve
        self.cape_horn = ll_to_vec(-55.98, -67.27)[None, :]
        self.ant_pen = ll_to_vec(-63.30, -58.80)[None, :]
        funnel_lons = np.linspace(-76.0, -48.0, 60)
        fl_la = np.radians(-59.0 + 1.8 * np.sin((funnel_lons + 64.0) * 0.14))
        fl_lo = np.radians(funnel_lons)
        self.drake_funnel = np.stack([np.cos(fl_la) * np.cos(fl_lo), np.cos(fl_la) * np.sin(fl_lo), np.sin(fl_la)], axis=-1)

        # Stars + subtle film grain
        g = np.random.default_rng(1980)
        sv = g.normal(size=(5600, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.pareto(2.4, 5600) * 0.14 + 0.04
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
        sky = (np.array((0.038, 0.030, 0.072), f32) * (1.0 - yy)[..., None]
               + np.array((0.070, 0.056, 0.124), f32) * yy[..., None]) * np.ones((H, W, 1), f32)
        lim = np.where(b < 0.0, per - 1.0, math.sqrt(cc) - 1.0 + b * 0.6).astype(f32)
        air = np.exp(-np.maximum(lim, 0.0) / 0.010)[..., None]
        air_wide = np.exp(-np.maximum(lim, 0.0) / 0.052)[..., None]
        # Subtle dual-tone cosmic rim: delicate cool-indigo with whisper of warm plum aura
        sky = (sky
               + air * np.array((0.46, 0.56, 0.94), f32) * 0.88
               + air_wide * np.array((0.20, 0.15, 0.34), f32) * 0.85)

        if not hit.all():
            z = self.stars_v @ F
            k = z > 0.2
            sx = W / 2.0 + f * (self.stars_v[k] @ R) / z[k]
            sy = cy - f * (self.stars_v[k] @ U) / z[k]
            m2 = self.stars_m[k] * (0.82 + 0.18 * np.sin(t * 2.0 + np.arange(k.sum())))
            ok = (sx > 2) & (sx < W - 3) & (sy > 2) & (sy < H - 3)
            st = np.zeros((H, W), f32)
            np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.2) * 2.0)
            st = cv2.GaussianBlur(st, (0, 0), 0.65)
            sky = sky + (st * (lim > 0.015))[..., None] * np.array((0.95, 0.92, 1.0), f32)

        out = sky
        if hit.any():
            tw, th = self.day.shape[1], self.day.shape[0]
            tx = (((lon + 180.0) / 360.0) * tw - 0.5).astype(f32)
            ty = (((90.0 - lat) / 180.0) * th - 0.5).astype(f32)
            dy = cv2.remap(self.day, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f32) / 255.0
            lt = cv2.remap(self.lights, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            ld = cv2.remap(self.land, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            cs = cv2.remap(self.coast, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            ir = cv2.remap(self.inner_rim, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
            el = cv2.remap(self.elev, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            gx = cv2.Sobel(el, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(el, cv2.CV_32F, 0, 1, scale=0.125)
            pole_fade = np.clip((88.5 - np.abs(lat)) / 6.5, 0.0, 1.0)
            sh = (np.clip((gx * -0.56 + gy * -0.48) / 1600.0, -0.58, 0.68) * pole_fade)[..., None]

            lum_d = dy.mean(axis=-1, keepdims=True)
            g_col = np.clip(lum_d * 0.42 + dy * 0.58, 0.0, 1.0) ** 0.92
            land_rgb = (g_col * np.array((0.27, 0.28, 0.45), f32) * 0.68
                        + np.array((0.030, 0.026, 0.058), f32)) * (1.0 + sh * 0.65)

            # Observatory-grade sculpted Antarctica: deep glacial navy-slate dome -> pale moonlit ice ridges + shelf rim!
            ant_mask = np.clip((-61.0 - lat) / 7.5, 0.0, 1.0)[..., None]
            el_smooth = cv2.GaussianBlur(el, (0, 0), 10.0)
            pole_sm = np.clip((-72.0 - lat) / 14.0, 0.0, 1.0)
            el_use = el * (1.0 - pole_sm) + el_smooth * pole_sm
            el_norm = np.clip(el_use / 3600.0, 0.0, 1.0)[..., None]
            sh_ant = sh * np.clip((82.0 - np.abs(lat)) / 10.0, 0.0, 1.0)[..., None]
            ant_rgb = (np.array((0.068, 0.088, 0.175), f32)
                       + el_norm * np.array((0.18, 0.23, 0.39), f32)
                       + (el_norm ** 2.2) * np.array((0.16, 0.18, 0.26), f32)
                       + ir * np.array((0.16, 0.24, 0.42), f32) * 0.85) * (1.0 + sh_ant * 0.55)
            land_rgb = land_rgb * (1.0 - 0.92 * ant_mask) + ant_rgb * (0.92 * ant_mask)

            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea_rgb = (np.array((0.038, 0.058, 0.152), f32) * (1.0 - 0.48 * dep)
                       + np.array((0.016, 0.026, 0.088), f32) * (0.48 * dep))

            glint_lon = ((t * 5.0 + 40.0) % 360.0) - 180.0
            dlon = ((lon - glint_lon + 180.0) % 360.0) - 180.0
            glint = np.exp(-(((lat + 50.0) / 28.0) ** 2 + (dlon / 48.0) ** 2))[..., None]
            sea_rgb = sea_rgb + glint * np.array((0.030, 0.046, 0.092), f32)

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            # Slightly warmer crisp coastlines in North Atlantic contrast beat!
            coast_col = np.array((0.76, 0.78, 0.92), f32) if t < 48.5 else np.array((0.92, 0.74, 0.62), f32)
            gnd = gnd + cs * coast_col * (0.42 if t < 48.5 else 0.52)
            bl = cv2.GaussianBlur(lt, (0, 0), 2.6)[..., None]
            gnd = gnd + (lt[..., None] * np.array((1.30, 0.92, 0.48), f32)
                         + bl * np.array((0.54, 0.30, 0.12), f32)) * 0.80 * ld

            cv_ang = np.clip(-(d0.astype(f32) * P0 + d1.astype(f32) * P1 + d2.astype(f32) * P2), 0.02, 1.0)
            am = (1.0 - np.exp(-0.048 / np.maximum(cv_ang, 0.05)))[..., None]
            gnd = gnd * (1.0 - am * 0.72) + np.array((0.20, 0.25, 0.52), f32) * (am * 0.72)
            aa = np.clip((1.0 - per.astype(f32)) * f / nr.astype(f32) / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0)[..., None] * (b < 0.0)[..., None]
            out = gnd * aa + sky * (1.0 - aa)

        br = np.maximum(out - 0.72, 0.0)
        out = out + cv2.GaussianBlur(br, (0, 0), 5) * 0.28 + cv2.GaussianBlur(br, (0, 0), 22) * 0.18
        out = np.clip(1.0 - np.exp(-out * 1.48), 0.0, 1.0) ** (1.0 / 1.48)
        out = np.clip(out + self.grain, 0.0, 1.0)
        return (out * 255.0).astype(np.float32)

    def draw_polar_graticule(self, img_f, cam, alpha=0.22):
        """Whisper-faint Swiss-watch polar parallels (60°S, 70°S, 80°S) & South Pole crosshair."""
        if alpha <= 0.02:
            return img_f
        gl = np.zeros((H, W), dtype=np.float32)
        for lat_d, vecs in self.grat_rings:
            px, py, vis = project_vec(cam, vecs)
            a_r = alpha * (1.15 if lat_d == -60.0 else 0.75)
            seg = []
            for x, y, v in zip(px, py, vis):
                if v and -40 <= x <= W + 40 and 120 <= y <= H - 120:
                    seg.append([int(round(x * SUB)), int(round(y * SUB))])
                else:
                    if len(seg) > 1:
                        cv2.polylines(gl, [np.array(seg, dtype=np.int32)], False, a_r, 1, cv2.LINE_AA, shift=SHIFT)
                    seg = []
            if len(seg) > 1:
                cv2.polylines(gl, [np.array(seg, dtype=np.int32)], False, a_r, 1, cv2.LINE_AA, shift=SHIFT)
        # Tiny South Pole crosshair tick
        spx, spy, svis = project_vec(cam, self.south_pole)
        if svis[0]:
            x0, y0 = int(round(float(spx[0]) * SUB)), int(round(float(spy[0]) * SUB))
            arm = 9 * SUB
            cv2.line(gl, (x0 - arm, y0), (x0 + arm, y0), alpha * 1.4, 1, cv2.LINE_AA, shift=SHIFT)
            cv2.line(gl, (x0, y0 - arm), (x0, y0 + arm), alpha * 1.4, 1, cv2.LINE_AA, shift=SHIFT)
        return np.clip(img_f + gl[..., None] * np.array((198, 214, 248), f32), 0.0, 255.0)

    def draw_drifters_and_comets(self, img_f, cam, t, dim_bg=0.0):
        px, py, vis = project_vec(cam, self.pt_vec)
        va = vis[self.seg_a] & vis[self.seg_b]
        if np.any(va):
            ia, ib = self.seg_a[va], self.seg_b[va]
            is_s, tier, bins = self.seg_s[va], self.seg_tier[va], self.seg_bin[va]
            x0 = np.round(px[ia] * SUB).astype(np.int32)
            y0 = np.round(py[ia] * SUB).astype(np.int32)
            x1 = np.round(px[ib] * SUB).astype(np.int32)
            y1 = np.round(py[ib] * SUB).astype(np.int32)
            on = ((x0 >= -20 * SUB) & (x0 <= (W + 20) * SUB) & (y0 >= -20 * SUB) & (y0 <= (H + 20) * SUB)
                  & (x1 >= -20 * SUB) & (x1 <= (W + 20) * SUB) & (y1 >= -20 * SUB) & (y1 <= (H + 20) * SUB))
            x0, y0, x1, y1, is_s, tier, bins = x0[on], y0[on], x1[on], y1[on], is_s[on], tier[on], bins[on]

            acc_0 = np.zeros((H, W), dtype=np.float32)  # Slow sapphire eddies (<0.24 m/s)
            acc_1 = np.zeros((H, W), dtype=np.float32)  # Mid glacial-cerulean ACC (0.24-0.45)
            acc_2 = np.zeros((H, W), dtype=np.float32)  # Fast molten amber-gold jets (>=0.45!)
            acc_n = np.zeros((H, W), dtype=np.float32)  # North comparison tracks
            layer = np.zeros((H, W), dtype=np.uint8)
            for b_i in range(14):
                mb = bins == b_i
                for mask_arr, acc in (
                    (is_s & (tier == 0) & mb, acc_0),
                    (is_s & (tier == 1) & mb, acc_1),
                    (is_s & (tier == 2) & mb, acc_2),
                    ((~is_s) & mb, acc_n),
                ):
                    if np.any(mask_arr):
                        layer.fill(0)
                        segs = np.stack([np.stack([x0[mask_arr], y0[mask_arr]], axis=1),
                                         np.stack([x1[mask_arr], y1[mask_arr]], axis=1)], axis=1)
                        cv2.polylines(layer, list(segs), False, 255, 1, cv2.LINE_AA, shift=SHIFT)
                        acc += layer.astype(np.float32) / 255.0

            # LUXURY 3-TIER VELOCITY COLOURWAY (rich sapphire -> cerulean-ice -> TRUE molten copper-gold jets!)
            d0 = np.tanh(acc_0 * 0.18) * 1.12
            d1 = np.tanh(acc_1 * 0.21) * 1.12
            d2 = np.tanh(acc_2 * 0.34) * 1.24
            dn = np.tanh(acc_n * 0.30) * 1.26

            # Gently carve out blue under strong golden jet cores so gold stays rich amber, NEVER pale white!
            jet_mask = np.clip(d2 * 0.72, 0.0, 0.85)[..., None]
            g1 = cv2.GaussianBlur(d1, (0, 0), 2.8)
            g2 = cv2.GaussianBlur(d2, (0, 0), 3.6)
            gn = cv2.GaussianBlur(dn, (0, 0), 3.0)

            rgb_blue = (
                d0[..., None] ** 0.96 * np.array((42, 86, 198), f32) * 0.72
                + d1[..., None] ** 0.94 * np.array((86, 170, 250), f32) * 0.78
                + g1[..., None] * np.array((56, 134, 228), f32) * 0.20
            )
            rgb_gold = (
                d2[..., None] ** 0.92 * np.array((252, 162, 68), f32) * 0.96
                + np.clip(d2 - 0.36, 0.0, 1.0)[..., None] * np.array((255, 222, 142), f32) * 0.62
                + g2[..., None] * np.array((236, 128, 58), f32) * 0.32
            )
            rgb_s = rgb_blue * (1.0 - jet_mask * 0.62) + rgb_gold
            rgb_n = (dn[..., None] ** 0.94 * np.array((224, 106, 88), f32) * 0.88
                     + np.clip(dn - 0.40, 0.0, 1.0)[..., None] * np.array((248, 188, 124), f32) * 0.56
                     + gn[..., None] * np.array((206, 90, 74), f32) * 0.28)
            op = 0.96 * (1.0 - dim_bg * 0.84)
            img_f = img_f + (rgb_s + rgb_n) * op

        # Live gliding real buoy comet tracers (speed-matched: ice vs molten gold jets!)
        c_ice = np.zeros((H, W), dtype=np.float32)
        c_gold = np.zeros((H, W), dtype=np.float32)
        c_n = np.zeros((H, W), dtype=np.float32)
        h_ice = np.zeros((H, W), dtype=np.float32)
        h_gold = np.zeros((H, W), dtype=np.float32)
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
            if cm["is_s"]:
                tgt, htgt = (c_gold, h_gold) if cm["is_jet"] else (c_ice, h_ice)
            else:
                tgt, htgt = c_n, h_n
            br = cm["bright"] * life * (1.0 - dim_bg * 0.84)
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
            (c_ice + cv2.GaussianBlur(c_ice, (0, 0), 2.2) * 0.7)[..., None] * np.array((142, 208, 255), f32) * 0.62
            + (h_ice + cv2.GaussianBlur(h_ice, (0, 0), 4.0) * 0.9)[..., None] * np.array((224, 244, 255), f32) * 0.72
            + (c_gold + cv2.GaussianBlur(c_gold, (0, 0), 2.4) * 0.75)[..., None] * np.array((248, 190, 114), f32) * 0.72
            + (h_gold + cv2.GaussianBlur(h_gold, (0, 0), 4.4) * 0.95)[..., None] * np.array((255, 238, 194), f32) * 0.84
            + (c_n + cv2.GaussianBlur(c_n, (0, 0), 2.2) * 0.7)[..., None] * np.array((240, 152, 108), f32) * 0.62
            + (h_n + cv2.GaussianBlur(h_n, (0, 0), 4.0) * 0.9)[..., None] * np.array((255, 224, 168), f32) * 0.72
        )
        return np.clip(img_f + comet_rgb, 0.0, 255.0)

    def draw_clockwise_arcs(self, ov, cam, t, alpha=1.0):
        """4 ultra-refined rotating clockwise flow chevrons gliding cleanly along -52°S."""
        if alpha <= 0.02:
            return
        ia = int(225 * alpha)
        base_rot = -t * 14.0  # Clockwise eastward looking up from South Pole!
        for k in range(4):
            lon0 = (base_rot + k * 90.0) % 360.0 - 180.0
            lons = np.linspace(lon0, lon0 + 24.0, 26)
            lr = np.radians(lons)
            vecs = np.stack([math.cos(self.flow_lat) * np.cos(lr),
                             math.cos(self.flow_lat) * np.sin(lr),
                             np.full_like(lr, math.sin(self.flow_lat))], axis=-1)
            px, py, vis = project_vec(cam, vecs)
            if not np.all(vis):
                continue
            pts = [(float(x), float(y)) for x, y in zip(px, py)]
            gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ly = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(gl).line(pts, fill=GOLD + (int(120 * alpha),), width=9)
            ld = ImageDraw.Draw(ly)
            ld.line(pts, fill=PAPER + (ia,), width=3)
            # Crisp sleek arrowhead tangent at leading tip
            tx, ty = pts[-1]
            bx, by = pts[-3]
            dx, dy = tx - bx, ty - by
            ln = math.hypot(dx, dy) + 1e-6
            ux, uy = dx / ln, dy / ln
            nx, ny = -uy, ux
            tri = [
                (tx + ux * 6.0, ty + uy * 6.0),
                (tx - ux * 13.0 + nx * 7.0, ty - uy * 13.0 + ny * 7.0),
                (tx - ux * 13.0 - nx * 7.0, ty - uy * 13.0 - ny * 7.0),
            ]
            ld.polygon(tri, fill=GOLD + (int(245 * alpha),))
            ov.alpha_composite(gl.filter(ImageFilter.GaussianBlur(4)))
            ov.alpha_composite(ly)

    def draw_drake_passage(self, img_f, ov, cam, t, alpha=1.0):
        """Precision serif caliper bracket + glowing eastward funnel pulse through 500-mi gap!"""
        if alpha <= 0.02:
            return img_f
        # Subtle glowing funnel wave shooting eastward through Drake Passage!
        fx, fy, fvis = project_vec(cam, self.drake_funnel)
        if np.sum(fvis) >= 4:
            pts = np.stack([np.round(fx[fvis] * SUB), np.round(fy[fvis] * SUB)], axis=1).astype(np.int32)
            fl = np.zeros((H, W), dtype=np.float32)
            cv2.polylines(fl, [pts], False, alpha * 0.48, 22, cv2.LINE_AA, shift=SHIFT)
            fl = cv2.GaussianBlur(fl, (0, 0), 14.0)
            img_f = img_f + fl[..., None] * np.array((248, 198, 122), f32) * 0.42

        cpx, cpy, cv_ = project_vec(cam, self.cape_horn)
        apx, apy, av_ = project_vec(cam, self.ant_pen)
        if not (cv_[0] and av_[0]):
            return np.clip(img_f, 0.0, 255.0)
        x0, y0 = float(cpx[0]), float(cpy[0])
        x1, y1 = float(apx[0]), float(apy[0])
        od = ImageDraw.Draw(ov)
        ia = int(255 * alpha)
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy) + 1e-6
        nx, ny = -dy / ln, dx / ln
        # Precision caliper line + perpendicular serif end-ticks!
        od.line([(x0, y0), (x1, y1)], fill=GOLD + (int(235 * alpha),), width=3)
        for ex, ey in ((x0, y0), (x1, y1)):
            od.line([(ex - nx * 11, ey - ny * 11), (ex + nx * 11, ey + ny * 11)], fill=GOLD + (ia,), width=3)
            od.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=PAPER + (ia,), outline=BG_INK + (ia,), width=2)
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        od.line([(mx + 10, my), (mx + 132, my)], fill=GOLD + (int(175 * alpha),), width=2)
        draw_text_soft(ov, (mx + 144, my - 10), "Drake Passage", font(INTER_B, 32), PAPER + (ia,), anchor="lm", shadow_alpha=245)
        draw_text_soft(ov, (mx + 144, my + 26), "500 mi  ·  800 km gap", font(INTER_B, 25), GOLD + (ia,), anchor="lm", shadow_alpha=245)
        draw_text_soft(ov, (x0 - 24, y0 - 28), "Cape Horn", font(INTER_B, 24), PAPER + (ia,), anchor="rm", shadow_alpha=242)
        draw_text_soft(ov, (x1 - 24, y1 + 34), "Antarctic Peninsula", font(INTER_B, 24), PAPER + (ia,), anchor="rm", shadow_alpha=242)
        return np.clip(img_f, 0.0, 255.0)

    def draw_hero_buoy(self, img_f, ov, cam, t, alpha=1.0):
        """Time-graded thermal ribbon for Hero Buoy 300234065259010 so Lap 1 & Lap 2 shine distinctly!"""
        if alpha <= 0.02:
            return img_f
        prog = ease_out3((t - 37.6) / 9.2)
        n_tot = len(self.hero_vecs)
        n_draw = max(4, int(round(prog * n_tot)))
        px, py, vis = project_vec(cam, self.hero_vecs[:n_draw])

        # Render in 18 smooth time chunks colored rose-copper (2019) -> molten gold (2021) -> champagne (2023)!
        glow_r = np.zeros((H, W, 3), dtype=np.float32)
        core_r = np.zeros((H, W, 3), dtype=np.float32)
        chunk = 88
        for s0 in range(0, n_draw - 1, chunk):
            s1 = min(n_draw, s0 + chunk + 1)
            u_age = (s0 + s1) / (2.0 * max(1, n_tot))
            if u_age < 0.50:
                col_g = lerp_rgb((212, 92, 82), (242, 168, 92), u_age / 0.50)
                col_c = lerp_rgb((244, 166, 140), (255, 224, 152), u_age / 0.50)
            else:
                col_g = lerp_rgb((242, 168, 92), (252, 222, 160), (u_age - 0.50) / 0.50)
                col_c = lerp_rgb((255, 224, 152), (255, 248, 228), (u_age - 0.50) / 0.50)
            # Subtle boost on Lap 2 (past day 1106) so it pops cleanly above Lap 1!
            lap_w = 1.18 if s0 >= 1106 else 0.88
            sub_v = vis[s0:s1]
            sub_x, sub_y = px[s0:s1], py[s0:s1]
            seg = []
            for x, y, v in zip(sub_x, sub_y, sub_v):
                if v and -40 <= x <= W + 40 and 80 <= y <= H - 80:
                    seg.append([int(round(x * SUB)), int(round(y * SUB))])
                else:
                    if len(seg) > 1:
                        pts = np.array(seg, dtype=np.int32)
                        cv2.polylines(glow_r, [pts], False, tuple(c * alpha * lap_w for c in col_g), 11, cv2.LINE_AA, shift=SHIFT)
                        cv2.polylines(core_r, [pts], False, tuple(c * alpha * lap_w for c in col_c), 3 if s0 < 1106 else 4, cv2.LINE_AA, shift=SHIFT)
                    seg = []
            if len(seg) > 1:
                pts = np.array(seg, dtype=np.int32)
                cv2.polylines(glow_r, [pts], False, tuple(c * alpha * lap_w for c in col_g), 11, cv2.LINE_AA, shift=SHIFT)
                cv2.polylines(core_r, [pts], False, tuple(c * alpha * lap_w for c in col_c), 3 if s0 < 1106 else 4, cv2.LINE_AA, shift=SHIFT)

        glow_r = cv2.GaussianBlur(glow_r, (0, 0), 5.5)
        img_f = img_f + glow_r * 0.62 + core_r * 0.96

        # Crisp real year milestones popping softly onto the ring (staggered so 2019 & 360° lap never collide!)
        od = ImageDraw.Draw(ov)
        ia = int(255 * alpha)
        for day_i, lbl, col in HERO_MILESTONES:
            if n_draw > day_i + 12 or (day_i == 1571 and n_draw >= n_tot - 2):
                mx, my, mvis = project_vec(cam, self.hero_vecs[day_i:day_i + 1])
                if mvis[0]:
                    x, y = float(mx[0]), float(my[0])
                    ma = ease5(min(1.0, (n_draw - day_i) / 40.0)) * alpha
                    if ma > 0.08:
                        od.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col + (int(255 * ma),), outline=BG_INK + (int(255 * ma),), width=2)
                        rx, ry = x - W / 2.0, y - 862.0
                        rl = math.hypot(rx, ry) + 1e-6
                        push = -42.0 if day_i == 0 else 44.0
                        lx, ly = x + (rx / rl) * push, y + (ry / rl) * push
                        draw_text_soft(ov, (lx, ly), lbl, font(INTER_B, 25), col + (int(250 * ma),), anchor="mm", shadow_alpha=248, blur=7)

        # Pulsing head dot at live buoy position
        if vis[n_draw - 1]:
            hx, hy = float(px[n_draw - 1]), float(py[n_draw - 1])
            hd = np.zeros((H, W), dtype=np.float32)
            cv2.circle(hd, (int(round(hx)), int(round(hy))), 6, alpha, -1, cv2.LINE_AA)
            img_f = img_f + (hd + cv2.GaussianBlur(hd, (0, 0), 8.0) * 1.3)[..., None] * np.array((255, 244, 214), f32)
            rp = (t * 0.95) % 1.0
            rr = 12.0 + 44.0 * rp
            od.ellipse([hx - rr, hy - rr, hx + rr, hy + rr], outline=GOLD + (int((1 - rp) * 195 * alpha),), width=2)
            od.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], fill=PAPER + (ia,), outline=BG_INK + (ia,), width=2)

        km_now = float(self.hero_km[n_draw - 1])
        mi_now = km_now * 0.621371
        laps = km_now / 32805.0
        draw_text_soft(ov, (W // 2 - 210, 1384), f"{mi_now:,.0f} mi", font(GLOOCK, 68), GOLD + (ia,), shadow_alpha=225)
        draw_text_soft(ov, (W // 2 - 210, 1438), f"{km_now:,.0f} km drifted", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)
        draw_text_soft(ov, (W // 2 + 210, 1384), f"{min(laps, 1.48):.2f}", font(GLOOCK, 74), PAPER + (ia,), shadow_alpha=225)
        draw_text_soft(ov, (W // 2 + 210, 1438), "laps around Antarctica", font(INTER_R, 22), STONE + (ia,), shadow_alpha=190)
        return np.clip(img_f, 0.0, 255.0)

    def draw_gyre_block_hint(self, ov, cam, t, alpha=1.0):
        """Subtle animated arc inside North Atlantic showing currents curling back off continents."""
        if alpha <= 0.02:
            return
        gpx, gpy, gvis = project_vec(cam, ll_to_vec(30.0, -42.0)[None, :])
        if not gvis[0]:
            return
        cx, cy = float(gpx[0]), float(gpy[0])
        r = 108.0
        ly = Image.new("RGBA", (280, 280), (0, 0, 0, 0))
        gl = Image.new("RGBA", (280, 280), (0, 0, 0, 0))
        ld, gd = ImageDraw.Draw(ly), ImageDraw.Draw(gl)
        ocx, ocy = 140.0, 140.0
        rot0 = -t * 0.9
        ia = int(235 * alpha)
        for arm in range(2):
            a0 = rot0 + arm * math.pi
            pts = [(ocx + r * math.cos(a0 - 1.15 * u), ocy - r * math.sin(a0 - 1.15 * u)) for u in np.linspace(0.0, 1.0, 24)]
            gd.line(pts, fill=COPPER + (int(115 * alpha),), width=9)
            ld.line(pts, fill=COPPER_LIGHT + (ia,), width=3)
            tx, ty = pts[-1]
            bx, by = pts[-3]
            dx, dy = tx - bx, ty - by
            ln = math.hypot(dx, dy) + 1e-6
            ux, uy = dx / ln, dy / ln
            nx, ny = -uy, ux
            ld.polygon([(tx + ux * 5, ty + uy * 5), (tx - ux * 12 + nx * 6, ty - uy * 12 + ny * 6), (tx - ux * 12 - nx * 6, ty - uy * 12 - ny * 6)], fill=PAPER + (ia,))
        ov.alpha_composite(gl.filter(ImageFilter.GaussianBlur(4)), (int(cx - 140), int(cy - 140)))
        ov.alpha_composite(ly, (int(cx - 140), int(cy - 140)))
        draw_text_soft(ov, (cx, cy), "Trapped gyre", font(INTER_B, 25), PAPER + (ia,), shadow_alpha=245, blur=7)

    def render_globe_scene(self, t, is_cover=False):
        cam = make_cam(*(CAM_KEYS[0][1:] if is_cover else cam_at(t)))
        img_f = self.render_globe(t, cam)
        if is_cover or t < 48.5:
            img_f = self.draw_polar_graticule(img_f, cam, alpha=0.22)

        dim_bg = 0.0
        if not is_cover and 37.2 <= t <= 48.3:
            dim_bg = ease5(min(1.0, (t - 37.2) / 0.6, (48.3 - t) / 0.6)) * 0.86
        img_f = self.draw_drifters_and_comets(img_f, cam, t, dim_bg=dim_bg)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if not is_cover and 29.0 <= t <= 37.0:
            da = ease5(min(1.0, (t - 29.0) / 0.55, (37.0 - t) / 0.55))
            img_f = self.draw_drake_passage(img_f, ov, cam, t, alpha=da)
        if not is_cover and 37.3 <= t <= 48.4:
            ha = ease5(min(1.0, (t - 37.3) / 0.5, (48.4 - t) / 0.5))
            img_f = self.draw_hero_buoy(img_f, ov, cam, t, alpha=ha)

        frame = Image.fromarray(img_f.astype(np.uint8)).convert("RGBA")
        frame.alpha_composite(self.scrim)

        # Delicate animated clockwise stream chevrons on P2!
        if not is_cover and 8.0 <= t <= 18.0:
            ca = ease5(min(1.0, (t - 8.0) / 0.65, (18.0 - t) / 0.55))
            self.draw_clockwise_arcs(ov, cam, t, alpha=ca)

        # North Atlantic trapped-gyre hint on P6!
        if not is_cover and 50.6 <= t <= 57.6:
            ga = ease5(min(1.0, (t - 50.6) / 0.6, (57.6 - t) / 0.5))
            self.draw_gyre_block_hint(ov, cam, t, alpha=ga)

        # Hook beacon at real hero buoy drop point (-54.8°S, -34.4°W)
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
                    od.ellipse([bx - 30, by - 30, bx + 30, by + 30], outline=GOLD + (int(120 * ba),), width=2)
                od.ellipse([bx - 16, by - 16, bx + 16, by + 16], outline=GOLD + (int(210 * ba),), width=2)
                od.ellipse([bx - 7, by - 7, bx + 7, by + 7], fill=GOLD + (ia_b,), outline=BG_INK + (ia_b,), width=2)
                draw_text_soft(ov, (bx, by + 48), "Drop here", font(INTER_B, 27), GOLD + (ia_b,), anchor="mm", shadow_alpha=248, blur=8)

        # Cover & scene titles (4:5 Feed & 3:4 Grid safe!)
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

        # Clean lifted-globe stats for P2 and P3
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
    w = AntarcticWorldV5()
    out_cover = os.path.join(HERE, "cover-antarctic-v5.jpg")
    out_feed = os.path.join(HERE, "cover-antarctic-v5-4x5.jpg")
    out_sheet = os.path.join(HERE, "check-sheet-antarctic-v5.jpg")

    cov = w.render_globe_scene(0.0, is_cover=True).convert("RGB")
    cov.save(out_cover, quality=94)
    cov.crop((0, 285, W, 1635)).save(out_feed, quality=92)
    print("Saved v5 cover & 4:5 crop:", out_cover, flush=True)

    ts = [0.6, 13.5, 25.5, 33.2, 41.5, 46.8, 53.2, 56.2, 62.5]
    lbs = [
        "0.6s · Speed jets + Graticule",
        "13.5s · Clockwise arcs",
        "25.5s · 173 Sv / 100+",
        "33.2s · Drake caliper + funnel",
        "41.5s · Buoy thermal Lap 1",
        "46.8s · 1.48 laps + years",
        "53.2s · North blocked gyre",
        "56.2s · Share hook",
        "62.5s · A year of skies.",
    ]
    tw, th, pad = 340, 604, 14
    sheet = Image.new("RGB", (tw * 3 + pad * 4, th * 3 + pad * 4), (12, 10, 20))
    dr = ImageDraw.Draw(sheet)
    lf = font(INTER_B, 17)
    for i, (ct, lb) in enumerate(zip(ts, lbs)):
        fr = w.render_frame(ct).convert("RGB").resize((tw, th), Image.LANCZOS)
        r, c = divmod(i, 3)
        x, y = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(fr, (x, y))
        dr.rounded_rectangle([x + 8, y + 8, x + 285, y + 34], 6, fill=(12, 10, 20))
        dr.text((x + 14, y + 10), lb, font=lf, fill=PAPER)
    sheet.save(out_sheet, quality=92)
    print("Saved v5 check sheet:", out_sheet, flush=True)


def run_shard(ci, nc, out_dir):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    w = AntarcticWorldV5()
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
