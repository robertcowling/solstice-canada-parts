"""render_shard.py: Voice-locked sharded perspective globe renderer for latitude-56 (v3).
Renders frames 0..1505 (0.0 -> 50.20s @ 30fps, 1080x1920), locked millisecond-for-millisecond
to the Sulafat voiceover take1.wav.
Product close (49.40..58.00s) and ducked VO/ambient mix are composed locally.
"""
import json
import math
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import griddata, make_interp_spline
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FONTS_DIR = os.path.join(HERE, "fonts")

DAY_WORLD = os.path.join(DATA_DIR, "day_4k.jpg")
NIGHT_WORLD = os.path.join(DATA_DIR, "night_4k.jpg")
CLOUDS_PATH = os.path.join(DATA_DIR, "clouds_4k.jpg")
H_WORLD = os.path.join(DATA_DIR, "h_2k.npz")
SST_PATH = os.path.join(DATA_DIR, "sst_grid.npz")
FACTS_PATH = os.path.join(DATA_DIR, "facts.json")
WORDMARK = os.path.join(HERE, "wordmark.png")

GLOOCK = os.path.join(FONTS_DIR, "Gloock-Regular.ttf")
INTER_M = os.path.join(FONTS_DIR, "Inter-Medium.ttf")
INTER_B = os.path.join(FONTS_DIR, "Inter-Bold.ttf")

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30
GLOBE_DUR = 50.2
N_GLOBE = int(round(GLOBE_DUR * FPS))  # 1506 frames

f32 = np.float32
BG_INK = (20, 17, 32)
PAPER = (245, 241, 234)
STONE = (204, 198, 210)
STONE_DIM = (146, 140, 162)
COPPER = (209, 126, 118)
COPPER_LIGHT = (232, 178, 142)
GOLD = (244, 208, 146)

CURRENTS = [
    [(25.5, -79.8), (29.5, -79.5), (34.2, -75.0), (37.8, -68.0), (41.0, -57.0),
     (44.5, -45.5), (48.5, -34.0), (52.6, -22.5), (56.0, -13.0), (59.2, -5.5),
     (62.8,   1.8), (66.5,   9.5)],
    [(33.0, -76.2), (37.0, -69.0), (40.2, -58.5), (43.5, -46.8), (47.2, -34.5),
     (51.0, -23.0), (54.4, -14.0), (56.8,  -8.2), (59.8,  -4.2)],
    [(35.0, -73.0), (39.0, -63.0), (42.2, -50.0), (45.8, -36.0), (49.2, -23.0),
     (52.4, -13.5), (54.8,  -9.0), (57.2,  -6.8)],
    [(38.5, -66.5), (43.5, -52.0), (49.0, -37.0), (54.5, -26.0), (58.8, -16.5),
     (61.5,  -7.5), (64.2,   2.5), (67.8,  11.0)],
    [(31.5, -77.5), (35.5, -67.5), (38.8, -55.0), (41.8, -42.0), (45.5, -30.0),
     (49.5, -19.5), (53.2, -12.5)],
    [(66.0, -61.5), (62.0, -59.5), (57.5, -57.5), (53.2, -53.5), (48.5, -49.5),
     (44.0, -51.5)],
    [(42.0, -155.0), (45.5, -148.0), (49.2, -141.5), (52.8, -136.5), (55.6, -133.8),
     (58.8, -139.0), (60.2, -146.0)],
]
CURRENT_WARM = [True, True, True, True, True, False, True]

# Voice-locked camera timeline (matches exact Sulafat VO beats!)
CAM_KEYS = [
    (0.00,  55.0,   14.0, 1.88, 35.0, 1085),  # Hook: full globe curve beneath title
    (3.20,  55.5,   15.5, 1.56, 34.5, 1075),  # Gentle push into Edinburgh <-> Moscow
    (6.20,  55.8,   17.0, 1.20, 34.0, 1055),  # Close! "why isn't it frozen?"
    (11.80, 55.6,   15.0, 1.24, 34.0, 1055),  # Hold close on Edinburgh & Moscow
    (15.20, 55.2,   13.0, 1.38, 34.5, 1060),  # "Edinburgh +4 ... Moscow -5"
    (18.60, 53.5,  -16.0, 1.90, 35.5, 1060),  # Pull west for "And Labrador, Canada? -12"
    (21.40, 53.0,  -20.0, 1.92, 35.5, 1060),
    (24.40, 48.0,  -34.0, 1.46, 35.5, 1045),  # Close push into Gulf Stream!
    (31.80, 52.0,  -23.0, 1.36, 35.5, 1045),  # Surge NE past Hebrides (11.3C) -> Norway (9.7C)
    (36.80, 53.5,  -18.0, 1.44, 35.5, 1045),  # Westerlies blowing warmth onto land
    (40.20, 54.5, -106.0, 1.94, 36.0, 1055),  # Sweep across Canada -> Ketchikan, AK
    (43.20, 54.5, -110.0, 1.92, 36.0, 1055),
    (46.20, 74.5,  -22.0, 2.26, 38.0,  890),  # Polar 56N ring + thermal bar
    (50.20, 75.5,  -16.0, 2.28, 38.0,  890),
]

CAPTIONS = [
    (6.40,  11.70, "Follow 56° North across the Atlantic —\nand the difference is wild."),
    (12.00, 18.00, "December average: Edinburgh +4°C.\nMoscow drops to −5°C."),
    (18.25, 21.40, "And Labrador, Canada?\nMinus twelve."),
    (22.10, 28.80, "Warm water from the Gulf Stream\nsurges northeast across the Atlantic."),
    (29.00, 32.80, "Even off Norway,\nthe sea stays near 10°C."),
    (33.10, 36.90, "And prevailing westerly winds\nblow that warmth onto land."),
    (37.50, 42.90, "On the Pacific coast, Ketchikan in Alaska\ngets the exact same oceanic lift."),
    (43.55, 48.20, "Same line around the Earth.\nFour totally different winters."),
]


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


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
            return tuple(a + (b - a) * u for a, b in zip(v0, v1))
    return CAM_KEYS[-1][1:]


def ll_to_vec(lat_deg, lon_deg):
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], dtype=np.float64)


def make_cam(center_lat, center_lon, dist, fov=35.0, screen_cy=1040.0):
    u = ll_to_vec(center_lat, center_lon)
    pole = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(center_lat) > 70.0:
        w = ease5((abs(center_lat) - 70.0) / 10.0)
        up_ref = pole * (1.0 - w) + ll_to_vec(0.0, center_lon + 180.0) * w
        up_ref /= np.linalg.norm(up_ref)
    else:
        up_ref = pole
    c = u * (1.0 + dist)
    F = -u
    R = np.cross(F, up_ref)
    R /= np.linalg.norm(R)
    U = np.cross(R, F)
    f = (W / 2.0) / math.tan(math.radians(fov / 2.0))
    return c, R, U, F, f, screen_cy


def project(cam, v):
    c, R, U, F, f, cy = cam
    q = v - c
    z = float(q @ F)
    if z <= 0.0:
        return 0.0, 0.0, False
    vis = float((c - v) @ v) > 0.02
    return W / 2.0 + f * float(q @ R) / z, cy - f * float(q @ U) / z, vis


def spline_curve(pts, n_samples=180):
    arr = np.array(pts, dtype=np.float64)
    t_orig = np.linspace(0.0, 1.0, len(arr))
    t_new = np.linspace(0.0, 1.0, n_samples)
    lons = np.unwrap(np.radians(arr[:, 1]))
    lats = np.radians(arr[:, 0])
    k = min(3, len(arr) - 1)
    sp_la = make_interp_spline(t_orig, lats, k=k)(t_new)
    sp_lo = make_interp_spline(t_orig, lons, k=k)(t_new)
    return np.degrees(sp_la), np.degrees(sp_lo)


def font(path, size, _c={}):
    k = (path, int(round(size)))
    if k not in _c:
        _c[k] = ImageFont.truetype(path, k[1])
    return _c[k]


def draw_text_soft(ov, xy, text, fnt, fill, anchor="mm", shadow_alpha=175, dy=3, blur=6):
    ia = fill[3] if len(fill) == 4 else 255
    if ia <= 2:
        return
    x, y = xy
    tw = int(ImageDraw.Draw(ov).textlength(text, font=fnt)) + 64
    th = int(fnt.size * 1.95) + 40
    st = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ax = {"mm": tw // 2, "lm": 32, "rm": tw - 32}[anchor]
    ay = th // 2
    if shadow_alpha > 0:
        ImageDraw.Draw(st).text((ax, ay + dy), text, font=fnt,
                                fill=(8, 6, 14, int(shadow_alpha * (ia / 255.0))), anchor=anchor)
        st = st.filter(ImageFilter.GaussianBlur(blur))
    ImageDraw.Draw(st).text((ax, ay), text, font=fnt, fill=fill, anchor=anchor)
    ov.alpha_composite(st, (int(round(x - ax)), int(round(y - ay))))


def sst_palette(temp_c):
    xp = np.array([-2.0,  3.0,  6.5,  9.5, 13.0, 17.5, 23.5], dtype=f32)
    rp = np.array([ 18,   28,   58,  108,  182,  226,  252], dtype=f32)
    gp = np.array([ 18,   38,   80,  104,  104,  132,  196], dtype=f32)
    bp = np.array([ 52,   92,  160,  172,  126,  104,  122], dtype=f32)
    return np.stack([np.interp(temp_c, xp, rp), np.interp(temp_c, xp, gp), np.interp(temp_c, xp, bp)], axis=-1) / 255.0


class Lat56World:
    def __init__(self):
        self.facts = json.load(open(FACTS_PATH, encoding="utf-8"))
        self.day = np.asarray(Image.open(DAY_WORLD).convert("RGB"), dtype=np.uint8)
        th, tw = self.day.shape[:2]
        ngt = np.asarray(Image.open(NIGHT_WORLD).convert("RGB"), dtype=f32)
        self.lights = np.clip((ngt.max(axis=-1) - 86.0) / 145.0, 0.0, 1.0) ** 1.25
        self.clouds = np.asarray(Image.open(CLOUDS_PATH).convert("L"), dtype=f32) / 255.0

        h_arr = np.load(H_WORLD)["h"].astype(f32)
        self.elev = cv2.resize(h_arr, (tw, th), interpolation=cv2.INTER_CUBIC)
        self.land = np.clip((self.elev + 10.0) / 30.0, 0.0, 1.0)
        coast_blur = cv2.GaussianBlur(self.land, (0, 0), 1.4)
        self.coast = np.clip((coast_blur - 0.15) * (1.0 - self.land) * 2.8, 0.0, 1.0)

        sd = np.load(SST_PATH)
        slats, slons, sst_raw = sd["lats"], sd["lons"], sd["sst"]
        glat, glon = np.meshgrid(slats, slons, indexing="ij")
        valid = np.isfinite(sst_raw)
        pts_v = np.stack([glat[valid], glon[valid]], axis=-1)
        vals_v = sst_raw[valid]
        clat = np.linspace(90, -90, 180)
        clon = np.linspace(-180, 180, 360)
        cglat, cglon = np.meshgrid(clat, clon, indexing="ij")
        fallback = 26.5 * np.cos(np.radians(np.clip(cglat, -80, 80))) ** 1.5 - 1.6
        interp_sst = griddata(pts_v, vals_v, (cglat, cglon), method="linear")
        inside = np.isfinite(interp_sst)
        mask_f = gaussian_filter(inside.astype(f32), 2.5)
        full_sst = gaussian_filter(np.where(inside, interp_sst, fallback).astype(f32), 1.2)
        self.sst_weight = np.clip(mask_f * 1.15, 0.0, 1.0).astype(f32)
        self.sst_rgb = (sst_palette(full_sst) * 255.0).astype(np.uint8)

        self.currents = [spline_curve(pts, 180) for pts in CURRENTS]

        g = np.random.default_rng(56)
        sv = g.normal(size=(4800, 3))
        sv /= np.linalg.norm(sv, axis=1)[:, None]
        self.stars_v = sv
        self.stars_m = g.pareto(2.4, 4800) * 0.14 + 0.04

        rng = np.random.default_rng(2026)
        self.grain = (rng.standard_normal((H, W)).astype(f32) * 0.008)[..., None]

        wm = Image.open(WORDMARK).convert("RGBA")
        self.wm_sm = wm.resize((134, int(round(wm.height * 134 / wm.width))), Image.LANCZOS)

        yy = np.arange(H, dtype=f32)
        top_a = np.clip((420.0 - yy) / 280.0, 0.0, 1.0) ** 1.3 * 165.0
        bot_a = np.clip((yy - 1480.0) / 300.0, 0.0, 1.0) ** 1.3 * 185.0
        sc = np.zeros((H, W, 4), dtype=np.uint8)
        sc[..., 0], sc[..., 1], sc[..., 2] = BG_INK
        sc[..., 3] = np.maximum(top_a, bot_a).astype(np.uint8)[:, None]
        self.scrim = Image.fromarray(sc)

    def render_globe(self, t, cam, sst_strength=0.65):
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
        sky = (np.array((0.055, 0.044, 0.095), f32) * (1.0 - yy)[..., None]
               + np.array((0.088, 0.072, 0.145), f32) * yy[..., None]) * np.ones((H, W, 1), f32)

        lim = np.where(b < 0.0, per - 1.0, math.sqrt(cc) - 1.0 + b * 0.6).astype(f32)
        air = np.exp(-np.maximum(lim, 0.0) / 0.011)[..., None]
        air_wide = np.exp(-np.maximum(lim, 0.0) / 0.046)[..., None]
        sky = sky + air * np.array((0.36, 0.44, 0.78), f32) * 0.85 + air_wide * np.array((0.18, 0.18, 0.36), f32) * 0.85

        if not hit.all():
            z = self.stars_v @ F
            k = z > 0.2
            sx = W / 2.0 + f * (self.stars_v[k] @ R) / z[k]
            sy = cy - f * (self.stars_v[k] @ U) / z[k]
            m2 = self.stars_m[k] * (0.82 + 0.18 * np.sin(t * 2.4 + np.arange(k.sum())))
            ok = (sx > 2) & (sx < W - 3) & (sy > 2) & (sy < H - 3)
            st = np.zeros((H, W), f32)
            np.add.at(st, (sy[ok].astype(int), sx[ok].astype(int)), np.minimum(m2[ok], 1.2) * 2.0)
            st = cv2.GaussianBlur(st, (0, 0), 0.65)
            sky = sky + (st * (lim > 0.014))[..., None] * np.array((0.92, 0.90, 1.0), f32)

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
            ctx = (((lon + t * 0.14 + 180.0) / 360.0) * tw - 0.5).astype(f32)
            cd = cv2.remap(self.clouds, ctx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            stx = (((lon + 180.0) / 360.0) * 360.0 - 0.5).astype(f32)
            sty = (((90.0 - lat) / 180.0) * 180.0 - 0.5).astype(f32)
            sst_c = cv2.remap(self.sst_rgb, stx, sty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f32) / 255.0
            sst_w = cv2.remap(self.sst_weight, stx, sty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]

            gx = cv2.Sobel(el, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(el, cv2.CV_32F, 0, 1, scale=0.125)
            sh = np.clip((gx * -0.58 + gy * -0.50) / 1800.0, -0.55, 0.70)[..., None]

            lum_d = dy.mean(axis=-1, keepdims=True)
            g_col = np.clip(lum_d * 0.44 + dy * 0.56, 0.0, 1.0) ** 0.88
            cold_wash = np.clip((lat - 45.0) / 25.0, 0.0, 1.0)[..., None]
            land_rgb = (g_col * np.array((0.34, 0.38, 0.55), f32) * 0.72
                        + np.array((0.042, 0.038, 0.076), f32)) * (1.0 + sh * 0.62)
            snow = np.clip((lum_d - 0.46) * 2.2, 0.0, 1.0) * cold_wash
            land_rgb = land_rgb * (1.0 - snow * 0.30) + np.array((0.56, 0.64, 0.80), f32) * (snow * 0.30)

            dep = np.clip(-el / 5500.0, 0.0, 1.0)[..., None]
            sea_base = (np.array((0.075, 0.105, 0.215), f32) * (1.0 - 0.42 * dep)
                        + np.array((0.045, 0.062, 0.145), f32) * (0.42 * dep))
            cv_ang = np.clip(-(d0.astype(f32) * P0 + d1.astype(f32) * P1 + d2.astype(f32) * P2), 0.02, 1.0)
            glint = (np.exp(-((1.0 - cv_ang) / 0.18) ** 2) * 0.08)[..., None] * np.array((0.55, 0.62, 0.88), f32)
            mix_sst = sst_strength * (0.35 + 0.65 * sst_w)
            sea_rgb = sea_base * (1.0 - mix_sst) + (sst_c * 0.82 + sea_base * 0.18) * mix_sst + glint

            gnd = sea_rgb * (1.0 - ld) + land_rgb * ld
            gnd = gnd + cs * np.array((0.62, 0.60, 0.66), f32) * 0.26
            c_op = (cd ** 1.6)[..., None] * (0.14 - 0.09 * ld)
            gnd = gnd * (1.0 - c_op) + np.array((0.76, 0.78, 0.90), f32) * c_op

            bl = cv2.GaussianBlur(lt, (0, 0), 2.5)[..., None]
            gnd = gnd + (lt[..., None] * np.array((1.42, 1.06, 0.60), f32)
                         + bl * np.array((0.68, 0.39, 0.17), f32)) * 1.08 * ld

            am = (1.0 - np.exp(-0.042 / np.maximum(cv_ang, 0.05)))[..., None]
            gnd = gnd * (1.0 - am * 0.68) + np.array((0.20, 0.24, 0.48), f32) * (am * 0.68)

            aa = np.clip((1.0 - per.astype(f32)) * f / nr.astype(f32) / max(math.sqrt(cc - 1.0), 0.05) + 0.5, 0.0, 1.0)[..., None] * (b < 0.0)[..., None]
            out = gnd * aa + sky * (1.0 - aa)

        br = np.maximum(out - 0.68, 0.0)
        out = out + cv2.GaussianBlur(br, (0, 0), 6) * 0.35 + cv2.GaussianBlur(br, (0, 0), 24) * 0.22
        out = np.clip(1.0 - np.exp(-out * 1.48), 0.0, 1.0) ** (1.0 / 1.48)
        out = np.clip(out + self.grain, 0.0, 1.0)
        return Image.fromarray((out * 255.0).astype(np.uint8)).convert("RGBA")

    def draw_lat_circle(self, img, cam, lat_deg=56.0, alpha=1.0):
        if alpha <= 0.02:
            return
        lons = np.linspace(-180.0, 180.0, 480)
        seg = []
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for lo in lons:
            x, y, vis = project(cam, ll_to_vec(lat_deg, lo))
            if vis and -120 <= x <= W + 120 and 120 <= y <= H - 120:
                seg.append((x, y))
            else:
                if len(seg) > 1:
                    gd.line(seg, fill=COPPER + (int(145 * alpha),), width=9)
                    od.line(seg, fill=GOLD + (int(235 * alpha),), width=3)
                seg = []
        if len(seg) > 1:
            gd.line(seg, fill=COPPER + (int(145 * alpha),), width=9)
            od.line(seg, fill=GOLD + (int(235 * alpha),), width=3)
        img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(5)))
        img.alpha_composite(ov)

    def draw_currents(self, img, cam, t, alpha=1.0):
        if alpha <= 0.02:
            return
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for idx, (lats, lons) in enumerate(self.currents):
            warm = CURRENT_WARM[idx]
            col_glow = (224, 128, 108) if warm else (86, 138, 224)
            col_core = (255, 220, 174) if warm else (182, 218, 255)
            pts = [project(cam, ll_to_vec(la, lo)) for la, lo in zip(lats, lons)]
            seg = []
            for x, y, vis in pts:
                if vis and -120 <= x <= W + 120 and 150 <= y <= H - 150:
                    seg.append((x, y))
                else:
                    if len(seg) > 1:
                        gd.line(seg, fill=col_glow + (int(115 * alpha),), width=10)
                        od.line(seg, fill=col_core + (int(96 * alpha),), width=2)
                    seg = []
            if len(seg) > 1:
                gd.line(seg, fill=col_glow + (int(115 * alpha),), width=10)
                od.line(seg, fill=col_core + (int(96 * alpha),), width=2)
            n_pts = len(pts)
            n_pack = 4 if warm else 2
            speed = 0.24 if warm else 0.14
            for p_i in range(n_pack):
                head = (t * speed + p_i / n_pack + idx * 0.17) % 1.0
                tail_len = 0.28
                sub_i0 = int(max(0, (head - tail_len) * (n_pts - 1)))
                sub_i1 = int(min(n_pts - 1, head * (n_pts - 1)))
                for k in range(sub_i0, sub_i1):
                    x0, y0, v0 = pts[k]
                    x1, y1, v1 = pts[k + 1]
                    if not (v0 and v1):
                        continue
                    frac = (k - sub_i0) / max(1, sub_i1 - sub_i0)
                    fade = math.sin(math.pi * head) ** 0.40 * (frac ** 1.25)
                    gd.line([(x0, y0), (x1, y1)], fill=col_glow + (int(245 * fade * alpha),), width=16)
                    od.line([(x0, y0), (x1, y1)], fill=col_core + (int(255 * fade * alpha),), width=5)
        img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(5)))
        img.alpha_composite(ov)

    def draw_city_pin(self, ov, cam, key, disp_name, lat_str, side, dx, dy, alpha, show_lat=False):
        if alpha <= 0.02:
            return
        info = self.facts["cities"][key]
        x, y, vis = project(cam, ll_to_vec(info["lat"], info["lon"]))
        if not vis or x < 30 or x > W - 30 or y < 220 or y > 1580:
            return
        temp = info["dec_mean"]
        t_txt = f"{round(temp):+d}°C" if round(temp) != 0 else "0°C"
        t_txt = t_txt.replace("-", "−")
        sub = f"{t_txt}  ·  {lat_str}" if show_lat else t_txt
        col_t = GOLD if temp >= 0 else (154, 198, 252)
        ia = int(255 * alpha)
        od = ImageDraw.Draw(ov)
        od.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(col_t[0], col_t[1], col_t[2], int(80 * alpha)))
        od.ellipse([x - 6, y - 6, x + 6, y + 6], fill=PAPER + (ia,), outline=BG_INK + (ia,), width=2)
        f_n, f_s = font(INTER_B, 31), font(INTER_B, 33)
        tw = max(od.textlength(disp_name, font=f_n), od.textlength(sub, font=f_s))
        tx, ty = x + dx, y + dy
        if side == "r" and tx + tw > W - 48:
            tx = W - 48 - tw
        elif side == "l" and tx - tw < 48:
            tx = 48 + tw
        lead_x = tx - 8 if side == "r" else tx + 8
        od.line([(x, y), (lead_x, ty)], fill=PAPER + (int(165 * alpha),), width=2)
        anch = "lm" if side == "r" else "rm"
        draw_text_soft(ov, (tx, ty - 15), disp_name, f_n, PAPER + (ia,), anchor=anch, shadow_alpha=225, blur=5)
        draw_text_soft(ov, (tx, ty + 21), sub, f_s, col_t + (ia,), anchor=anch, shadow_alpha=225, blur=5)

    def draw_sst_tag(self, ov, cam, lat, lon, txt, warm, alpha):
        if alpha <= 0.02:
            return
        x, y, vis = project(cam, ll_to_vec(lat, lon))
        if not vis or x < 60 or x > W - 60 or y < 260 or y > 1540:
            return
        f_t = font(INTER_B, 28)
        tw = ImageDraw.Draw(ov).textlength(txt, font=f_t) / 2.0
        x = min(max(x, 54 + tw), W - 54 - tw)
        col = GOLD if warm else (164, 206, 255)
        draw_text_soft(ov, (x, y), txt, f_t, col + (int(240 * alpha),), anchor="mm", shadow_alpha=215, blur=5)

    def draw_comparison_strip(self, ov, alpha):
        if alpha <= 0.02:
            return
        ia = int(255 * alpha)
        items = [
            ("Nain, Labrador", "56.5°N", self.facts["cities"]["Nain"]["dec_mean"],      (132, 174, 240)),
            ("Moscow",         "55.8°N", self.facts["cities"]["Moscow"]["dec_mean"],    (168, 176, 218)),
            ("Ketchikan, AK",  "55.3°N", self.facts["cities"]["Ketchikan"]["dec_mean"], (236, 174, 134)),
            ("Edinburgh",      "56.0°N", self.facts["cities"]["Edinburgh"]["dec_mean"], (246, 210, 146)),
        ]
        od = ImageDraw.Draw(ov)
        bx0, bx1, by = 104, W - 104, 1344
        for px in range(bx0, bx1):
            u = (px - bx0) / (bx1 - bx0)
            tc = -15.0 + u * 23.0
            rgb = tuple(int(v * 255) for v in sst_palette(np.array([tc], f32))[0])
            od.line([(px, by - 5), (px, by + 5)], fill=rgb + (int(240 * alpha),), width=1)
        x0c = bx0 + (0.0 - (-15.0)) / 23.0 * (bx1 - bx0)
        od.line([(x0c, by - 14), (x0c, by + 14)], fill=PAPER + (int(175 * alpha),), width=2)
        draw_text_soft(ov, (x0c, by - 28), "0°C", font(INTER_M, 20), STONE + (int(225 * alpha),), shadow_alpha=175)
        for i, (nm, lat_s, val, col) in enumerate(items):
            ux = bx0 + (val - (-15.0)) / 23.0 * (bx1 - bx0)
            od.ellipse([ux - 8, by - 8, ux + 8, by + 8], fill=col + (ia,), outline=PAPER + (ia,), width=2)
            col_i, row_i = i % 2, i // 2
            lx = 104 if col_i == 0 else W // 2 + 44
            rx = W // 2 - 44 if col_i == 0 else W - 104
            cy = 1432 + row_i * 86
            tv = f"{round(val):+d}°C".replace("-", "−")
            draw_text_soft(ov, (lx, cy), nm, font(INTER_B, 27), PAPER + (ia,), anchor="lm", shadow_alpha=180)
            draw_text_soft(ov, (lx, cy + 30), lat_s, font(INTER_M, 20), STONE_DIM + (int(225 * alpha),), anchor="lm", shadow_alpha=140)
            draw_text_soft(ov, (rx, cy + 12), tv, font(INTER_B, 38), col + (ia,), anchor="rm", shadow_alpha=190)

    def draw_caption(self, ov, t):
        for a, b, txt in CAPTIONS:
            if a <= t <= b:
                al = ease5(min(1.0, (t - a) / 0.35, (b - t) / 0.35))
                if al <= 0.02:
                    return
                lines = txt.split("\n")
                cy, lh = 1664, 52
                y0 = cy - (len(lines) - 1) * lh / 2.0
                for i, l in enumerate(lines):
                    draw_text_soft(ov, (W // 2, y0 + i * lh), l, font(INTER_B, 42), PAPER + (int(255 * al),), shadow_alpha=225, blur=7)
                return

    def draw_chrome(self, ov, alpha=1.0):
        draw_text_soft(ov, (W // 2, 74), "warmsector.com", font(INTER_B, 26), STONE + (int(225 * alpha),), shadow_alpha=140)
        wmc = self.wm_sm.copy()
        if alpha < 0.999:
            wmc.putalpha(wmc.getchannel("A").point(lambda v: int(v * alpha)))
        ov.alpha_composite(wmc, (W // 2 - wmc.width // 2, 1806))
        draw_text_soft(ov, (W // 2, 1876), "ERA5 1991–2020  ·  Open-Meteo Marine SST  ·  NASA Marble", font(INTER_M, 17), STONE_DIM + (int(190 * alpha),), shadow_alpha=110)

    def render_frame(self, t):
        clat, clon, dist, fov, scy = cam_at(t)
        cam = make_cam(clat, clon, dist, fov=fov, screen_cy=scy)
        if t < 18.0:
            sst_s = 0.56 + 0.14 * ease5((t - 6.0) / 8.0)
        elif t < 42.5:
            sst_s = 0.80
        else:
            sst_s = 0.62
        frame = self.render_globe(t, cam, sst_strength=sst_s)
        frame.alpha_composite(self.scrim)
        self.draw_lat_circle(frame, cam, lat_deg=56.0, alpha=0.95)
        self.draw_currents(frame, cam, t, alpha=0.58 + 0.42 * ease5((t - 20.0) / 2.6))

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if t < 6.2:
            self.draw_city_pin(ov, cam, "Edinburgh", "Edinburgh", "56.0°N", "l", -20, -40, 1.0, show_lat=True)
            self.draw_city_pin(ov, cam, "Moscow",    "Moscow",    "55.8°N", "l", -16,  52, 1.0, show_lat=True)
        elif t < 21.8:
            a_p = ease5((t - 6.2) / 0.6)
            self.draw_city_pin(ov, cam, "Edinburgh", "Edinburgh", "56.0°N", "l", -18, -32, a_p)
            self.draw_city_pin(ov, cam, "Moscow",    "Moscow",    "55.8°N", "l", -16,  52, a_p * (1.0 - ease5((t - 18.0) / 1.2)))
            self.draw_city_pin(ov, cam, "Nain",      "Labrador",  "56.5°N", "r",  18, -28, ease5((t - 17.5) / 1.2))
        elif t < 37.1:
            a_s = ease5((t - 21.8) / 0.8) * (1.0 - ease5((t - 36.0) / 1.0))
            self.draw_city_pin(ov, cam, "Edinburgh", "Edinburgh", "56.0°N", "l", -18, -42, a_s)
            self.draw_city_pin(ov, cam, "Nain",      "Labrador",  "56.5°N", "l", -18, -26, a_s)
            self.draw_sst_tag(ov, cam, 40.5, -49.0, "Gulf Stream · 23.5°C", True, a_s)
            self.draw_sst_tag(ov, cam, 55.2, -45.0, "3.9°C", False, a_s)
            self.draw_sst_tag(ov, cam, 54.0, -19.0, "11.3°C", True, a_s)
            self.draw_sst_tag(ov, cam, 64.5,   3.0, "9.7°C", True, a_s * 0.95)
        elif t < 43.3:
            a_p = ease5((t - 37.2) / 0.8) * (1.0 - ease5((t - 42.4) / 0.9))
            self.draw_city_pin(ov, cam, "Ketchikan", "Ketchikan, AK", "55.3°N", "r",  20,  34, a_p, show_lat=True)
            self.draw_city_pin(ov, cam, "Churchill", "Churchill",     "58.8°N", "r",  18, -28, a_p)
            self.draw_sst_tag(ov, cam, 48.0, -138.0, "8.3°C sea", True, a_p)
        else:
            a_c = ease5((t - 43.5) / 0.9)
            self.draw_city_pin(ov, cam, "Edinburgh", "Edinburgh", "56°N", "r",  14, -22, a_c)
            self.draw_city_pin(ov, cam, "Moscow",    "Moscow",    "56°N", "r",  14,  18, a_c)
            self.draw_city_pin(ov, cam, "Nain",      "Labrador",  "56°N", "l", -14, -22, a_c)
            self.draw_city_pin(ov, cam, "Ketchikan", "Ketchikan", "55°N", "l", -14,  18, a_c)
            self.draw_comparison_strip(ov, a_c)

        if t < 6.2:
            ha = 1.0 - ease5((t - 5.3) / 0.85)
            ia = int(255 * ha)
            draw_text_soft(ov, (W // 2, 136), "Same latitude  ·  56°N  ·  December average", font(INTER_M, 25), GOLD + (ia,), shadow_alpha=155)
            draw_text_soft(ov, (W // 2, 224), "Edinburgh is further", font(GLOOCK, 84), PAPER + (ia,), shadow_alpha=190, blur=7)
            draw_text_soft(ov, (W // 2, 314), "north than Moscow.", font(GLOOCK, 84), PAPER + (ia,), shadow_alpha=190, blur=7)
            draw_text_soft(ov, (W // 2, 392), "So why isn't it frozen?", font(INTER_B, 34), COPPER_LIGHT + (ia,), shadow_alpha=175)
        else:
            ta = ease5((t - 5.8) / 0.6)
            ia = int(255 * ta)
            if t < 21.8:
                ey, hd = "December average · ERA5 1991–2020", "One line. Two worlds."
            elif t < 37.1:
                ey, hd = "23 December 2026 · Ocean surface temp", "The heat conveyor."
            elif t < 43.3:
                ey, hd = "North Pacific · Same latitude", "Alaska gets it too."
            else:
                ey, hd = "Around 56° North · December average", "Four climates, one line."
            draw_text_soft(ov, (W // 2, 148), ey, font(INTER_M, 25), STONE + (ia,), shadow_alpha=160)
            draw_text_soft(ov, (W // 2, 238), hd, font(GLOOCK, 82), PAPER + (ia,), shadow_alpha=185, blur=7)

        self.draw_caption(ov, t)
        self.draw_chrome(ov, alpha=0.95)
        frame.alpha_composite(ov)
        return frame.convert("RGB")


def main():
    assert len(sys.argv) == 5 and sys.argv[1] == "--part", "usage: --part i n out_dir"
    ci, nc, out_dir = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    os.makedirs(out_dir, exist_ok=True)
    f0 = (N_GLOBE * ci) // nc
    f1 = (N_GLOBE * (ci + 1)) // nc
    out_mp4 = os.path.join(out_dir, f"part_{ci:02d}.mp4")

    world = Lat56World()
    cmd = [
        FF, "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        proc.stdin.write(world.render_frame(fi / FPS).tobytes())
        if (fi - f0) % 10 == 0 or fi == f1 - 1:
            print(f"[part {ci:02d}] {fi - f0 + 1}/{f1 - f0} ({fi / FPS:.2f}s)", flush=True)
    proc.stdin.close()
    assert proc.wait() == 0, f"encode failed for part {ci}"
    print(f"DONE {out_mp4} ({os.path.getsize(out_mp4)/1048576:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
