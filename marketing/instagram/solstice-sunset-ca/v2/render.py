"""render.py: Canada solstice Reel v2 (21 December 2026), drawn on a globe, one script for picture and sound.

    py marketing/instagram/solstice-sunset-ca/v2/render.py --stills OUTDIR 1 9 17   # look at frames
    py marketing/instagram/solstice-sunset-ca/v2/render.py --chunk I N OUT.mp4        # one part (GitHub runners)
    py marketing/instagram/solstice-sunset-ca/v2/render.py --join DIR                 # parts + voice -> mp4
    py marketing/instagram/solstice-sunset-ca/v2/render.py --cover                    # cover and check sheet

Canada reaches from Lake Erie to 82.5N, so a flat map stretches the Arctic out of shape: this is an
orthographic globe looking down on the country, the pole near the top. The sun is NOAA's, per pixel.
The picture is timed to voice/full_take.wav (Gemini TTS, Sulafat; words in voice/words.json).
Every figure on screen is in SHOWN and checked by verify() against sun.py (rounded to the nearest minute,
as timeanddate.com shows them; Ottawa, Whitehorse, Toronto and Iqaluit were also checked there).

Data (not in git, fetch() gets them): NASA GIBS WMS, EPSG:4326. blue.png/black.png: lat 30..90, lon -180..-20,
8192 x 3072. blue_world.png/black_world.png: the whole world, 8192 x 4096 (the far side of the globe).
"""
import json
import math
import os
import subprocess
import sys
import urllib.request
import wave
from datetime import date, timedelta

import cartopy.io.shapereader as shpreader
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "marketing/instagram/county-maps/daylight"))
from sun import times  # noqa: E402

DATA = os.path.join(HERE, "data")
FONTS = os.path.join(ROOT, "studio/jobs/history/fonts/static")
GLOOCK = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf")
INTER_M = os.path.join(FONTS, "Inter-Regular.ttf")
INTER_SB = os.path.join(FONTS, "Inter-Bold.ttf")
INTER_B = os.path.join(FONTS, "Inter-Bold.ttf")
WORDMARK = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
PRINT = os.path.join(ROOT, "products/shop/skies-dusk-framed.jpg")
VOICE = os.path.join(HERE, "voice/full_take_v2.wav")  # full_take.wav with the Vancouver line from vancouver_take.wav spliced in

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30
# The picture is laid out on the first take's clock ("scene time"). The Vancouver line that replaced the Yukon one
# runs 2.14 s longer, so real time is stretched over that scene and shifted after it (tau()).
SHIFT = 2.14
OLD_A, OLD_B = 38.0, 47.9
DURATION = 83.5 + SHIFT
N_FRAMES = int(round(DURATION * FPS))
SR = 48000
DAY = date(2026, 12, 21)

HI = dict(lon0=-180.0, lon1=-20.0, lat0=30.0, lat1=90.0, w=8192, h=3072)
LO = dict(lon0=-180.0, lon1=180.0, lat0=-90.0, lat1=90.0, w=8192, h=4096)
for _g in (HI, LO):
    _g["ppd"] = _g["w"] / (_g["lon1"] - _g["lon0"])

BG = (20, 17, 32)
PAPER = (245, 241, 234)
STONE = (200, 194, 204)
DIM = (146, 142, 158)
COPPER = (202, 128, 110)
COPPER_L = (232, 170, 142)
GOLD = (243, 199, 128)
ICE = (150, 176, 240)

# name: (lat, lon, utc offset h, zone, sunset, daylight), 21 December 2026, local clock time.
# Since 1 November 2026 BC (UTC-7), Alberta and the NWT (UTC-6) and Manitoba (UTC-5) keep summer time all year;
# Saskatchewan (UTC-6) and Yukon (UTC-7) already did. The east is on standard time. (timeanddate.com, 21 Dec 2026)
SHOWN = {
    "Iqaluit": (63.75, -68.52, -5, "EST", "1:42pm", "4h 20m"),
    "St. John's": (47.56, -52.71, -3.5, "NST", "4:12pm", "8h 26m"),
    "Halifax": (44.65, -63.57, -4, "AST", "4:37pm", "8h 48m"),
    "Montreal": (45.50, -73.57, -5, "EST", "4:13pm", "8h 42m"),
    "Ottawa": (45.42, -75.70, -5, "EST", "4:22pm", "8h 43m"),
    "Toronto": (43.65, -79.38, -5, "EST", "4:43pm", "8h 56m"),
    "Winnipeg": (49.90, -97.14, -5, "", "5:29pm", "8h 05m"),
    "Regina": (50.45, -104.62, -6, "CST", "4:57pm", "8h 00m"),
    "Yellowknife": (62.45, -114.37, -6, "", "4:04pm", "4h 57m"),
    "Edmonton": (53.55, -113.49, -6, "", "5:16pm", "7h 27m"),
    "Calgary": (51.05, -114.07, -6, "", "5:31pm", "7h 54m"),
    "Whitehorse": (60.72, -135.06, -7, "MST", "4:47pm", "5h 38m"),
    "Vancouver": (49.28, -123.12, -7, "", "5:16pm", "8h 11m"),
    "Middle Island": (41.685, -82.68, -5, "EST", "5:03pm", "9h 09m"),
}
ALERT = (82.50, -62.35)
INUVIK = (68.36, -133.72)
POLAR_EDGE = 67.4  # north of here the sun does not rise today (sun.py)

# (start, end, text) in video seconds; the script's words, timed by voice/words.json
CAPTIONS = [
    (0.00, 3.55, "Today is the shortest day\nof the year in Canada."),
    (3.85, 7.05, "And at the very top,\nthere's no day at all."),
    (7.30, 12.95, "In Alert, Nunavut, the most northerly\nsettlement on Earth, it's dark at noon."),
    (13.15, 17.85, "The sun set in mid-October, and\nwon't be back until late February."),
    (18.10, 21.30, "In Inuvik, it went down\nin early December."),
    (21.40, 24.60, "They hold a festival when\nit comes back, in January."),
    (24.85, 27.95, "Iqaluit gets 4 hours\nand 20 minutes."),
    (28.05, 31.65, "The sun sets at 1:42\nin the afternoon."),
    (31.95, 33.85, "Now watch the dark arrive."),
    (34.10, 37.75, "Not just from the east,\nbut down from the Arctic."),
    (38.15, 42.05, "This year, most of western Canada\nkept its summer clocks."),
    (42.25, 46.95, "So in Vancouver, the sun\nnow sets at 5:16,"),
    (47.35, 49.75, "an hour later than last winter."),
    (50.29, 53.09, "Ottawa gets 8 hours\nand 43 minutes."),
    (53.14, 58.39, "Toronto a little more, and Canada's\nsouthern tip, in Lake Erie, just over 9."),
    (58.54, 63.09, "From tomorrow, the light comes\nback, fastest in the north."),
    (63.49, 67.09, "By the end of January, Iqaluit\ngains nearly three hours."),
    (67.29, 69.29, "Toronto, just under one."),
    (69.49, 73.09, "So here is the whole country\nin hours of daylight:"),
    (73.24, 77.39, "from none at all in the Arctic,\nto 9 on Lake Erie."),
    (77.69, 83.54, "Every sunrise and sunset of your\nyear, on one print. From Warm Sector."),
]
CLOSE_T = 75.30


def tau(t):
    """Real video seconds -> scene seconds."""
    if t < OLD_A:
        return t
    if t < OLD_B + SHIFT:
        return OLD_A + (t - OLD_A) * (OLD_B - OLD_A) / (OLD_B - OLD_A + SHIFT)
    return t - SHIFT


def utc(h, m=0):
    return h * 60 + m


# the sun: (video seconds, UTC minutes on 21 December; past 1440 is the evening's later hours)
TIME_KEYS = [
    (0.0, utc(17, 40)), (7.0, utc(17, 20)),
    (8.6, utc(16, 10)), (17.6, utc(16, 20)),
    (19.2, utc(20, 50)), (24.4, utc(21, 0)),
    (25.3, utc(14, 0)), (31.0, utc(18, 52)),
    (32.0, utc(18, 30)), (38.0, utc(22, 35)), (41.6, utc(23, 50)), (44.0, utc(24, 22)), (47.6, utc(24, 26)),
    (48.8, utc(19, 30)), (56.0, utc(19, 40)),
    (57.4, utc(19, 0)), (67.2, utc(18, 40)), (DURATION, utc(18, 30)),
]
# camera: (seconds, centre lon, centre lat, globe radius px)
CAM_KEYS = [
    (0.0, -96.0, 72.0, 600.0), (7.0, -96.0, 70.0, 700.0),
    (8.9, -71.0, 78.6, 2500.0), (17.6, -69.0, 79.0, 2650.0),
    (19.4, -129.0, 66.5, 2500.0), (24.4, -130.0, 66.8, 2650.0),
    (25.8, -71.0, 62.6, 2800.0), (31.0, -70.0, 62.8, 2950.0),
    (32.8, -96.0, 60.0, 1040.0), (38.0, -96.0, 60.0, 1060.0),
    (40.2, -116.0, 58.0, 1500.0), (47.6, -117.0, 57.5, 1560.0),
    (49.2, -78.0, 44.6, 3300.0), (56.0, -78.5, 44.4, 3450.0),
    (58.0, -96.0, 60.5, 1040.0), (DURATION, -96.0, 60.5, 1060.0),
]
MAP_CY = 930


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def keyed(keys, t, fn=ease5):
    if t <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if a[0] <= t <= b[0]:
            u = fn((t - a[0]) / max(1e-6, b[0] - a[0]))
            return tuple(p + (q - p) * u for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]


def window(t, a, b, fade=0.35):
    return ease((t - a) / fade) * ease((b - t) / fade)


def font(path, size, _c={}):
    k = (path, size)
    if k not in _c:
        _c[k] = ImageFont.truetype(path, size)
    return _c[k]


def fmt12(local_min):
    m = int(round(local_min)) % 1440
    return f"{m // 60 % 12 or 12}:{m % 60:02d}{'am' if m < 720 else 'pm'}"


def day_len(lat, lon=-95.0, day=DAY):
    """Minutes of daylight, 0 in polar night and 1440 in polar day."""
    try:
        sr, ss = times(lat, lon, day)
        return ss - sr
    except ValueError:
        doy = (day - date(day.year, 1, 1)).days
        dec = -23.44 * math.cos(2 * math.pi * (doy + 10) / 365)
        return 1440.0 if 90 - lat + dec > 0 else 0.0


def verify():
    def mins(s):
        h, m = s[:-2].split(":")
        return (int(h) % 12) * 60 + int(m) + (720 if s.endswith("pm") else 0)

    bad = []
    for name, (lat, lon, off, _z, ss_s, len_s) in SHOWN.items():
        sr, ss = times(lat, lon, DAY)
        h, m = len_s.split("h ")
        for label, shown, calc in (("set", mins(ss_s), ss + off * 60), ("light", int(h) * 60 + int(m[:-1]), ss - sr)):
            if abs(shown - round(calc)) > 0.6:
                bad.append(f"{name} {label}: shown {shown}, computed {calc:.1f}")
    assert not bad, bad
    assert day_len(*ALERT) == 0 and day_len(*INUVIK) == 0
    assert abs(day_len(63.75, -68.52, date(2027, 1, 31)) - day_len(63.75, -68.52) - 165) < 2   # +2h 45m
    assert abs(day_len(43.65, -79.38, date(2027, 1, 31)) - day_len(43.65, -79.38) - 56) < 2    # +56m


def solar(lat, lon, utc_min):
    """Sun altitude in degrees on 21 December 2026 (NOAA)."""
    R = math.radians
    jd = 2451545.0 + (DAY - date(2000, 1, 1)).days + utc_min / 1440.0 - 0.5
    jc = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    M = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    C = (math.sin(R(M)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
         + math.sin(R(2 * M)) * (0.019993 - 0.000101 * jc) + math.sin(R(3 * M)) * 0.000289)
    om = 125.04 - 1934.136 * jc
    lam = L0 + C - 0.00569 - 0.00478 * math.sin(R(om))
    eps = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0 \
        + 0.00256 * math.cos(R(om))
    dec = math.asin(math.sin(R(eps)) * math.sin(R(lam)))
    y = math.tan(R(eps / 2.0)) ** 2
    eq = 4.0 * math.degrees(y * math.sin(2 * R(L0)) - 2 * e * math.sin(R(M))
                            + 4 * e * y * math.sin(R(M)) * math.cos(2 * R(L0))
                            - 0.5 * y * y * math.sin(4 * R(L0)) - 1.25 * e * e * math.sin(2 * R(M)))
    ha = np.radians((utc_min + eq + 4.0 * lon) / 4.0 - 180.0)
    la = np.radians(lat)
    s = np.sin(la) * math.sin(dec) + np.cos(la) * math.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))


def fetch():
    os.makedirs(DATA, exist_ok=True)
    for g, suffix in ((HI, ""), (LO, "_world")):
        base = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
                f"&CRS=EPSG:4326&BBOX={g['lat0']:.0f},{g['lon0']:.0f},{g['lat1']:.0f},{g['lon1']:.0f}"
                f"&WIDTH={g['w']}&HEIGHT={g['h']}&STYLES=&FORMAT=image/png")
        for name, q in (("blue", "&LAYERS=BlueMarble_NextGeneration&TIME=2004-12-01"),
                        ("black", "&LAYERS=VIIRS_Black_Marble&TIME=2016-01-01")):
            p = os.path.join(DATA, f"{name}{suffix}.png")
            if not os.path.exists(p):
                urllib.request.urlretrieve(base + q, p)
        p = os.path.join(DATA, f"ice{suffix}.png")   # sea ice this week: GHRSST MUR, 19 December 2026
        if not os.path.exists(p):
            iw, ih = (4096, 1536) if g is HI else (g["w"], g["h"])
            urllib.request.urlretrieve(base.replace(f"&WIDTH={g['w']}&HEIGHT={g['h']}", f"&WIDTH={iw}&HEIGHT={ih}")
                                       + "&LAYERS=GHRSST_L4_MUR_Sea_Ice_Concentration&TIME=2026-12-19", p)


# ---- the globe -------------------------------------------------------------
def inverse(cam, xs, ys):
    """Screen pixel centres -> (lat, lon, rho, Z). Off the disc, the limb point (for continuous shading)."""
    lon0, lat0, R = cam
    X, Y = np.meshgrid((xs - W / 2) / R, (MAP_CY - ys) / R)
    rho = np.sqrt(X * X + Y * Y)
    k = np.where(rho > 0.9995, 0.9995 / np.maximum(rho, 1e-9), 1.0)
    X, Y = X * k, Y * k
    Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    p0 = math.radians(lat0)
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p0) + Y * math.cos(p0), -1, 1)))
    lon = lon0 + np.degrees(np.arctan2(X, Z * math.cos(p0) - Y * math.sin(p0)))
    lon = (lon + 180.0) % 360.0 - 180.0
    return lat.astype(np.float32), lon.astype(np.float32), rho.astype(np.float32), Z.astype(np.float32)


def to_xy(lat, lon, cam):
    lon0, lat0, R = cam
    p, p0, dl = math.radians(lat), math.radians(lat0), math.radians(lon - lon0)
    x = W / 2 + R * math.cos(p) * math.sin(dl)
    y = MAP_CY - R * (math.cos(p0) * math.sin(p) - math.sin(p0) * math.cos(p) * math.cos(dl))
    vis = math.sin(p0) * math.sin(p) + math.cos(p0) * math.cos(p) * math.cos(dl)
    return int(round(x)), int(round(y)), vis


def raster(g, polys, value=255, size=None):
    """Polygons [(exterior, [holes])] in lon/lat onto a texture grid."""
    im = Image.new("L", (g["w"], g["h"]), 0)
    d = ImageDraw.Draw(im)

    def xy(cs):
        return [((x - g["lon0"]) * g["ppd"], (g["lat1"] - y) * g["ppd"]) for x, y in cs]

    for ext, holes in polys:
        d.polygon(xy(ext), fill=value)
    for ext, holes in polys:
        for h in holes:
            d.polygon(xy(h), fill=0)
    return np.array(im)


def ice_conc(path):
    """GIBS colours back to sea-ice concentration (0..255): blue low, through green and yellow to red, pink and white full."""
    a = np.array(Image.open(path).convert("RGBA"))
    hsv = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    hue = hsv[..., 0] / 255 * 360
    hue = np.where(hue > 300, 0, hue)
    sat = hsv[..., 1] / 255
    c = np.where((a[..., 0] > 250) & (np.abs(a[..., 1].astype(int) - a[..., 2]) < 4), 0.92 + 0.08 * (1 - sat),
                 0.15 + 0.7 * (1 - np.clip(hue, 0, 240) / 240))
    c = np.where(a[..., 3] > 0, c, 0)
    return np.clip(c * 255, 0, 255).astype(np.uint8)


def geoms(g):
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        yield list(p.exterior.coords), [list(h.coords) for h in p.interiors]


class World:
    def __init__(self):
        fetch()
        Image.MAX_IMAGE_PIXELS = None
        countries = list(shpreader.Reader(shpreader.natural_earth(resolution="50m", category="cultural",
                                                                   name="admin_0_countries")).records())
        lakes = [p for r in shpreader.Reader(shpreader.natural_earth(resolution="50m", category="physical",
                                                                       name="lakes")).records()
                 for p in geoms(r.geometry)]
        all_land = [p for r in countries for p in geoms(r.geometry)]
        canada = [p for r in countries if r.attributes["NAME"] == "Canada" for p in geoms(r.geometry)]
        prov = json.load(open(os.path.join(DATA, "ca-provinces.geojson"), encoding="utf-8"))

        self.levels = {}
        for key, g, suffix in (("hi", HI, ""), ("lo", LO, "_world")):
            day = np.array(Image.open(os.path.join(DATA, f"blue{suffix}.png")).convert("RGB"), np.float32)
            lum = day @ np.array((0.299, 0.587, 0.114), np.float32)
            day = day * 0.72 + lum[..., None] * 0.28
            day = np.clip((day / 255.0) ** 0.76 * 255.0 * 1.18, 0, 255) * np.array((1.02, 0.99, 0.95), np.float32)
            day = np.clip(day, 0, 255).astype(np.uint8)

            night = np.array(Image.open(os.path.join(DATA, f"black{suffix}.png")).convert("RGB"), np.float32) / 255.0
            r, gg, b = night[..., 0], night[..., 1], night[..., 2]
            warm = np.clip((r * 0.6 + gg * 0.4) - np.maximum(b - 0.12, 0) * 0.35, 0, 1)
            # moonlit snow glows broad and dim (up to about 0.2); towns are small and bright
            bgv = gaussian_filter(warm, 10.0 * g["ppd"] / 51.2)
            lights = np.clip((warm - np.maximum(0.225, bgv + 0.06)) / 0.45, 0, 1) ** 0.7
            glow = gaussian_filter(lights, 3.0 * g["ppd"] / 51.2 + 0.6)

            land = raster(g, all_land)
            can = raster(g, canada)
            lk = raster(g, lakes)
            land[lk > 0] = 0
            can[lk > 0] = 0
            coast = cv2.morphologyEx(land, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            layers = {"day": day, "lights": (lights * 255).astype(np.uint8),
                      "glow": np.clip(glow * 255 * 1.6, 0, 255).astype(np.uint8),
                      "land": land, "canada": can, "coast": coast,
                      "ice": cv2.resize(ice_conc(os.path.join(DATA, f"ice{suffix}.png")), (g["w"], g["h"]),
                                        interpolation=cv2.INTER_LINEAR)}
            if key == "hi":
                bl = Image.new("L", (g["w"], g["h"]), 0)
                d = ImageDraw.Draw(bl)
                for f in prov["features"]:
                    for poly in f["geometry"]["coordinates"]:
                        ring = poly[0]
                        if len(ring) > 3:
                            d.line([((x - g["lon0"]) * g["ppd"], (g["lat1"] - y) * g["ppd"]) for x, y in ring],
                                   fill=255, width=3)
                b_ = np.array(bl)
                b_[land == 0] = 0
                layers["prov"] = b_
                self.levels["hi"] = layers
                self.levels["hi2"] = {k: cv2.resize(v, (g["w"] // 2, g["h"] // 2), interpolation=cv2.INTER_AREA)
                                      for k, v in layers.items()}
            else:
                self.levels["lo"] = layers

        rng = np.random.default_rng(2112)

        def noise(sy, sx, lo=4.0):
            n = rng.standard_normal((1024, 1024)).astype(np.float32)
            a = gaussian_filter(n, (sy, sx), mode="wrap") - 0.85 * gaussian_filter(n, (sy * lo, sx * lo), mode="wrap")
            return (a / (a.std() + 1e-6)).astype(np.float32)

        self.swell, self.mid, self.fine = noise(19, 6, 3.6), noise(5, 1.5, 4.2), noise(2.3, 0.7)
        self.grain = (np.random.default_rng(7).standard_normal((H, W)).astype(np.float32) * 1.3)[..., None]

        yy = np.arange(H, dtype=np.float32)
        top = np.clip((560 - yy) / 250, 0, 1) * 0.92
        bot = np.clip((yy - 1400) / 190, 0, 1) ** 1.2 * 0.93
        self.scrim = np.maximum(top, bot)[:, None, None].astype(np.float32)

        sky = np.zeros((H, W, 3), np.float32) + np.array(BG, np.float32)
        st = np.random.default_rng(11)
        n = 700
        sx, sy = st.integers(0, W, n), st.integers(0, H, n)
        sb = st.random(n) ** 3 * 120
        for x, y, b in zip(sx, sy, sb):
            sky[y, x] += b
        self.sky = cv2.GaussianBlur(sky, (3, 3), 0.6)

        wm = Image.open(WORDMARK).convert("RGBA")
        self.wm_sm = wm.resize((140, round(wm.height * 140 / wm.width)), Image.LANCZOS)
        self.wm_lg = wm.resize((230, round(wm.height * 230 / wm.width)), Image.LANCZOS)
        self.print_im = Image.open(PRINT).convert("RGB")

        # whole-hour daylight edges: latitude where the day is exactly h hours long (0 = the polar night edge)
        self.edges = {}
        for h in (0, 4, 5, 6, 7, 8, 9):
            lo, hi = 35.0, 70.0
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if day_len(mid) > max(h * 60, 0.01) else (lo, mid)
            self.edges[h] = (lo + hi) / 2

    def sample(self, lat, lon, level):
        """Every layer at these points: the detailed texture where it reaches, the world one elsewhere."""
        g = HI
        L = self.levels[level]
        ppd = g["ppd"] / (2 if level == "hi2" else 1)
        mx = ((lon - g["lon0"]) * ppd - 0.5).astype(np.float32)
        my = ((g["lat1"] - lat) * ppd - 0.5).astype(np.float32)
        out = {k: cv2.remap(v, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
               for k, v in L.items()}
        whi = (np.clip((g["lon1"] - 0.5 - lon) / 1.5, 0, 1) * np.clip((lon - g["lon0"] - 0.5) / 1.5, 0, 1)
               * np.clip((lat - g["lat0"] - 0.5) / 1.5, 0, 1)).astype(np.float32)
        if whi.min() < 0.999:
            # the world texture, at a quarter of the screen, scaled up
            ql, qn = lat[1::4, 1::4], lon[1::4, 1::4]
            G = LO
            lx = ((qn - G["lon0"]) * G["ppd"] - 0.5).astype(np.float32)
            ly = ((G["lat1"] - ql) * G["ppd"] - 0.5).astype(np.float32)
            for k, v in self.levels["lo"].items():
                lv = cv2.remap(v, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
                lv = cv2.resize(lv, (lat.shape[1], lat.shape[0]), interpolation=cv2.INTER_LINEAR)
                wk = whi[..., None] if lv.ndim == 3 else whi
                out[k] = out[k] * wk + lv * (1 - wk)
            out["prov"] = out["prov"] * whi
        return out

    def base(self, t, utc_min, cam, bands=0.0, sweep=1.0):
        lon0, lat0, R = cam
        xs = np.arange(W, dtype=np.float32) + 0.5
        ys = np.arange(H, dtype=np.float32) + 0.5
        lat, lon, rho, Z = inverse(cam, xs, ys)
        level = "hi" if R * math.pi / 180 > HI["ppd"] / 1.6 else "hi2"
        S = self.sample(lat, lon, level)
        day = S["day"]
        # December: snow on the land (by latitude: optical snow maps can't see in the polar night), less on the
        # wet Pacific coast and the Lake Erie shore
        lum = (day @ np.array((0.299, 0.587, 0.114), np.float32))[..., None] / 255.0
        snow = np.clip((lat - 43.0) / 5.5, 0, 1)
        snow = snow * np.where((lon < -122.3) & (lat < 56.0), 0.35, 1.0)
        snow = snow[..., None] * 0.86
        open_ = np.clip((lum - 0.12) / 0.28, 0, 1)
        snowed = day * 0.30 + np.array((222, 230, 242), np.float32) * (0.50 + 0.45 * open_) * 0.78
        day = day * (1 - snow) + snowed * snow
        ice = S["ice"][..., None] / 255.0
        land = S["land"][..., None] / 255.0
        can = S["canada"][..., None] / 255.0
        coast = S["coast"][..., None] / 255.0
        prov = S["prov"][..., None] / 255.0

        alt = cv2.resize(solar(lat[2::4, 2::4], lon[2::4, 2::4], utc_min).astype(np.float32), (W, H),
                         interpolation=cv2.INTER_LINEAR)[..., None]

        # sea, at half size, tiled on the ground so it turns with the globe
        hl, hn = lat[1::2, 1::2], lon[1::2, 1::2]
        wk = 15.0 * min(1.0, R / 2200.0)
        nx_ = (((hn - lon0 + 540) % 360 - 180) * np.cos(np.radians(hl)) * wk).astype(np.float32)
        ny_ = (-hl * wk).astype(np.float32)

        def tile(n, du, dv):
            return cv2.remap(n, nx_ + np.float32(du), ny_ + np.float32(dv), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        hgt = tile(self.swell, -t * 2.2, t * 1.5) * 0.62 + tile(self.mid, -t * 6.0, -t * 3.2) * 0.42 \
            + tile(self.fine, t * 4.2, -t * 5.0) * 0.22
        gy, gx = np.gradient(hgt)
        px, py = -gx * 0.55, -gy * 0.55
        inv = 1.0 / np.sqrt(px * px + py * py + 1.0)
        nxv, nyv, nzv = px * inv, py * inv, inv
        a2 = alt[1::2, 1::2, 0]
        sday = np.clip((a2 + 0.65) / 2.6, 0, 1)
        sday = sday * sday * (3 - 2 * sday)
        twi = np.exp(-((a2 + 0.3) / 1.55) ** 2)
        d1 = np.clip(nxv * -0.25 + nyv * 0.31 + nzv * 0.918, 0, 1)
        d2 = np.clip(nxv * 0.26 + nyv * -0.22 + nzv * 0.94, 0, 1)
        xp = [-8.0, -3.6, -1.6, -0.7, 0.05, 0.85, 2.0, 4.0, 7.0]
        sea = np.stack([np.interp(a2, xp, c).astype(np.float32) for c in ([18, 25, 34, 88, 136, 94, 72, 78, 84],
                                                                          [15, 21, 28, 60, 84, 84, 88, 98, 106],
                                                                          [29, 40, 52, 74, 92, 122, 146, 160, 170])], axis=-1)
        far = min(1.0, max(0.35, (R - 500.0) / 1500.0))
        lobes = far * (((d2 ** 9) * (0.28 + 0.72 * sday))[..., None] * np.array((20, 28, 52), np.float32)
                 + ((d1 ** 14) * (0.14 + 0.5 * sday + 0.35 * twi))[..., None] * np.array((60, 40, 46), np.float32)
                 + ((d1 ** 46) * (0.08 + 0.4 * sday + 0.75 * twi))[..., None] * np.array((150, 94, 84), np.float32)
                 + ((d1 ** 135) * (0.05 + 0.25 * sday + 0.95 * twi))[..., None] * np.array((226, 184, 156), np.float32))
        sea = sea + lobes + np.exp(-((a2 + 0.15) / 0.7) ** 2)[..., None] * np.array((54, 26, 22), np.float32)
        sea = cv2.resize(sea.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

        df = np.clip((alt + 0.85) / 3.4, 0, 1)
        df = df * df * (3 - 2 * df)
        land_rgb = (day * 0.15 + np.array((17, 15, 30), np.float32)) * (1 - df) + day * (0.84 + 0.26 * df) * df
        land_rgb += np.exp(-((alt + 0.35) / 1.15) ** 2) * np.array((66, 33, 23), np.float32)
        on = np.clip((-alt + 0.05) / 1.75, 0, 1)
        on = on * on * (3 - 2 * on)
        strength = on * (0.35 + 0.65 * can)
        land_rgb += strength * (S["glow"][..., None] / 255.0 * np.array((230, 146, 76), np.float32) * 1.4
                                + S["lights"][..., None] / 255.0 * np.array((255, 232, 190), np.float32) * 1.7)
        # everywhere that is not Canada steps back
        grey = (land_rgb @ np.array((0.299, 0.587, 0.114), np.float32))[..., None]
        outside = (grey * 0.55 + land_rgb * 0.45) * 0.55 + np.array((14, 13, 26), np.float32) * 0.45
        land_rgb = land_rgb * can + outside * (1 - can)

        if bands > 0.001:
            e = self.edges
            idx = np.zeros(lat.shape, np.int64)
            for h in (9, 8, 7, 6, 5, 4):
                idx += (lat > e[h]).astype(np.int64)
            idx += (lat > e[0]).astype(np.int64)
            cols = np.array(BAND_COLOURS, np.float32)[idx]
            shade = 0.80 + 0.22 * (day @ np.array((0.299, 0.587, 0.114), np.float32))[..., None] / 255.0
            pxdeg = R * math.pi / 180
            line = np.zeros(lat.shape, np.float32)
            for h in (9, 8, 7, 6, 5, 4, 0):
                line += np.exp(-((lat - e[h]) * pxdeg / 1.6) ** 2)
            line = np.clip(line, 0, 1)[..., None]
            banded = cols * shade * (1 - 0.55 * line) + np.array(PAPER, np.float32) * 0.55 * line
            front = 84.0 - 44.0 * sweep
            shown = np.clip((lat - front) * 0.8, 0, 1)[..., None]
            k = can * shown * bands
            land_rgb = land_rgb * (1 - k) + banded * k
            land_rgb = land_rgb * (1 - 0.45 * (1 - can) * bands)
            sea = sea * (1 - 0.34 * bands) + np.array((34, 30, 62), np.float32) * 0.34 * bands

        # sea ice, lit like the land
        icecol = np.array((206, 216, 232), np.float32) * (0.92 + 0.08 * cv2.resize(hgt, (W, H))[..., None] * 0.5)
        ice_rgb = (icecol * 0.13 + np.array((17, 15, 30), np.float32)) * (1 - df) + icecol * (0.80 + 0.22 * df) * df
        ice_rgb += np.exp(-((alt + 0.35) / 1.15) ** 2) * np.array((66, 33, 23), np.float32)
        ik = np.clip(ice * 1.1, 0, 1) * (1 - 0.6 * bands)
        sea = sea * (1 - ik) + ice_rgb * ik
        rgb = sea * (1 - land) + land_rgb * land
        night_px = np.clip((-alt - 0.35) / 1.8, 0, 1)
        ccol = np.array((112, 114, 138), np.float32) * night_px + np.array((182, 170, 154), np.float32) * (1 - night_px)
        ck = coast * (0.22 + 0.35 * can)
        rgb = rgb * (1 - ck) + ccol * ck
        pk = prov * can * 0.28 * (1 - 0.6 * bands)
        rgb = rgb * (1 - pk) + ccol * pk

        # the globe: a little darker at the limb, a thin air glow round it, stars beyond
        r_ = rho[..., None]
        rgb = rgb * (0.70 + 0.30 * np.sqrt(np.clip(Z, 0, 1)))[..., None]
        lit = np.clip((alt + 4) / 8, 0, 1)
        air = lit * np.array((96, 132, 214), np.float32) + (1 - lit) * np.array((52, 46, 96), np.float32)
        px_r = (r_ - 1) * R
        rim_in = np.exp(-(np.clip(-px_r, 0, None) / (0.012 * R + 6)) ** 1.5) * 0.55
        rgb = rgb * (1 - rim_in * 0.35) + air * rim_in * 0.35
        disc = np.clip(0.5 - px_r, 0, 1)
        rim_out = np.exp(-(np.clip(px_r, 0, None) / (0.018 * R + 8)) ** 1.2) * 0.85
        space = self.sky + air * rim_out
        return (rgb * disc + space * (1 - disc)).astype(np.float32)


# 0 hours, 1-3 hours, 4, 5, 6, 7, 8, 9: night violet to gold
BAND_COLOURS = [(246, 212, 142), (238, 178, 120), (214, 128, 112), (150, 108, 154), (86, 104, 172),
                (92, 82, 158), (66, 58, 124), (38, 33, 70)]
BAND_COLOURS = BAND_COLOURS  # index 0 is south of the 9 hour edge; 7 is the polar night


class Frame:
    def __init__(self):
        self.ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.ov)

    def text(self, xy, s, path, size, fill=PAPER, a=1.0, anchor="mm", shadow=150):
        if a <= 0.01:
            return
        f = font(path, size)
        x0, y0, x1, y1 = self.d.textbbox(xy, s, font=f, anchor=anchor)
        pad = 18
        box = (int(x0) - pad, int(y0) - pad, int(x1) + pad, int(y1) + pad)
        st = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (0, 0, 0, 0))
        sd = ImageDraw.Draw(st)
        o = (xy[0] - box[0], xy[1] - box[1])
        if shadow:
            sd.text((o[0], o[1] + 3), s, font=f, fill=(6, 5, 12, int(shadow * a)), anchor=anchor)
            st = st.filter(ImageFilter.GaussianBlur(5))
            sd = ImageDraw.Draw(st)
        sd.text(o, s, font=f, fill=fill + (int(255 * a),), anchor=anchor)
        self.paste(st, box[0], box[1])

    def paste(self, im, x, y):
        if x < 0 or y < 0:
            im = im.crop((max(0, -x), max(0, -y), im.width, im.height))
            x, y = max(0, x), max(0, y)
        self.ov.alpha_composite(im, (x, y))

    def panel(self, box, a=1.0, fill=(18, 15, 28), alpha=232, radius=14):
        if a <= 0.01:
            return
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(lay).rounded_rectangle(box, radius, fill=fill + (int(alpha * a),),
                                              outline=PAPER + (int(38 * a),), width=1)
        self.ov.alpha_composite(lay)


def head(F, a, kicker, big, sub=None, big_size=150, big_fill=PAPER):
    F.text((W // 2, 168), kicker, INTER_SB, 31, GOLD, a)
    F.text((W // 2, 282), big, GLOOCK, big_size, big_fill, a)
    if sub:
        F.text((W // 2, 388), sub, INTER_SB, 33, PAPER, a, shadow=235)


def tag(F, x, y, dx, dy, name, detail, a, lit=False, size=27):
    if a <= 0.02:
        return
    fn, fd = font(INTER_SB, size), font(INTER_B, size - 3)
    w = int(max(F.d.textlength(name, font=fn), F.d.textlength(detail, font=fd))) + 26
    h = int(size * 2.45)
    cx, cy = x + dx, y + dy
    x0 = min(max(cx - w // 2, 20), W - 20 - w)
    box = [x0, cy - h // 2, x0 + w, cy + h // 2]
    col = COPPER_L if lit else PAPER
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.line([(x, y), (min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3]))], fill=col + (int(190 * a),), width=2)
    d.rounded_rectangle(box, 9, fill=(18, 15, 28, int(226 * a)), outline=PAPER + (int(50 * a),), width=1)
    d.text((x0 + w / 2, cy - size * 0.54), name, font=fn, fill=PAPER + (int(255 * a),), anchor="mm")
    d.text((x0 + w / 2, cy + size * 0.58), detail, font=fd, fill=col + (int(255 * a),), anchor="mm")
    d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col + (int(255 * a),), outline=BG + (int(255 * a),), width=2)
    F.ov.alpha_composite(lay)


def place(F, cam, latlon, dx, dy, name, detail, a, lit=False, size=27):
    x, y, vis = to_xy(*latlon, cam)
    if vis > 0.05 and -200 < x < W + 200 and 0 < y < H:
        tag(F, x, y, dx, dy, name, detail, a * ease(vis / 0.2), lit, size)


def city(F, cam, name, dx, dy, detail, a, lit=False, size=27):
    place(F, cam, SHOWN[name][:2], dx, dy, name, detail, a, lit, size)


def parallel(F, cam, lat, a, colour, label=None, lx=None):
    """A dashed line along a parallel, with a label at longitude lx."""
    if a <= 0.02:
        return
    pts = []
    for lon in np.arange(-180, 180.01, 0.5):
        x, y, vis = to_xy(lat, float(lon), cam)
        pts.append((x, y) if vis > 0 else None)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    run = 0.0
    for p, q in zip(pts, pts[1:]):
        if p is None or q is None:
            continue
        seg = math.hypot(q[0] - p[0], q[1] - p[1])
        if (run // 18) % 2 == 0:
            d.line([p, q], fill=colour + (int(210 * a),), width=3)
        run += seg
    F.ov.alpha_composite(lay)
    if label:
        x, y, vis = to_xy(lat, lx, cam)
        if vis > 0:
            w = F.d.textlength(label, font=font(INTER_SB, 27)) + 30
            F.panel([x - w / 2, y - 22, x + w / 2, y + 22], a, alpha=215, radius=9)
            F.text((x, y), label, INTER_SB, 27, colour, a, shadow=0)


def dark_card(F, a, n):
    """Months without the sun: Alert, then Inuvik. Dates from sun.py."""
    if a <= 0.02:
        return
    F.panel([60, 1080, 1020, 1395], a, alpha=238)
    F.text((540, 1118), "Days without a sunrise", INTER_SB, 30, GOLD, a, shadow=0)
    d0, d1 = date(2026, 10, 1), date(2027, 3, 31)
    x0, x1 = 300, 980

    def X(d):
        return x0 + (d - d0).days / (d1 - d0).days * (x1 - x0)

    for lab, d in (("Oct", date(2026, 10, 1)), ("Nov", date(2026, 11, 1)), ("Dec", date(2026, 12, 1)),
                   ("Jan", date(2027, 1, 1)), ("Feb", date(2027, 2, 1)), ("Mar", date(2027, 3, 1))):
        F.text((X(d) + 2, 1362), lab, INTER_M, 25, DIM, a, anchor="lm", shadow=0)
        F.d.line([(X(d), 1172), (X(d), 1340)], fill=PAPER + (int(26 * a),), width=1)
    rows = ((ALERT, "Alert", "4\u00bd months"), (INUVIK, "Inuvik", "a month"))
    for i, (ll, name, span) in enumerate(rows[:n]):
        k = a
        y = 1210 + i * 82
        lat, lon = ll
        a_ = DAY
        while day_len(lat, lon, a_) == 0:
            a_ -= timedelta(days=1)
        b_ = DAY
        while day_len(lat, lon, b_) == 0:
            b_ += timedelta(days=1)
        F.text((90, y), name, INTER_B, 32, PAPER, k, anchor="lm", shadow=0)
        F.panel([X(a_ + timedelta(days=1)), y - 20, X(b_), y + 20], k, fill=(46, 38, 92), alpha=255, radius=9)
        F.text(((X(a_) + X(b_)) / 2, y), span, INTER_B, 28, PAPER, k, shadow=0)
    tx = X(DAY)
    F.d.line([(tx, 1160), (tx, 1340)], fill=COPPER_L + (int(255 * a),), width=3)
    F.text((tx, 1150), "today", INTER_B, 25, COPPER_L, a, shadow=0)


def turn_chart(F, t, a):
    """Daylight from today to midsummer: Alert, Iqaluit, Toronto."""
    if a <= 0.02:
        return
    F.panel([60, 500, 1020, 1395], a, alpha=238, radius=18)
    x0, x1, y0, y1 = 150, 975, 570, 1262

    def Y(mins):
        return y1 - mins / 1440 * (y1 - y0)

    for h in (0, 6, 12, 18, 24):
        F.d.line([(x0, Y(h * 60)), (x1, Y(h * 60))], fill=PAPER + (int(30 * a),), width=1)
        F.text((x0 - 18, Y(h * 60)), f"{h}h", INTER_M, 26, DIM, a, anchor="rm", shadow=0)
    end = date(2027, 6, 21)
    span = (end - DAY).days

    def X(d):
        return x0 + (d - DAY).days / span * (x1 - x0)

    for lab, d in (("Dec", DAY), ("Feb", date(2027, 2, 1)), ("Apr", date(2027, 4, 1)), ("Jun", end)):
        F.text((X(d), y1 + 34), lab, INTER_M, 26, DIM, a, shadow=0)
    jan = date(2027, 1, 31)
    F.d.line([(X(jan), y0), (X(jan), y1)], fill=GOLD + (int(90 * a),), width=2)
    F.text((X(jan) + 10, y0 + 18), "31 Jan", INTER_SB, 25, GOLD, a, anchor="lm", shadow=0)
    grow = ease((t - 57.0) / 6.0)
    n = max(2, int(span * grow) + 1)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    series = ((ALERT, STONE, 5), ((63.75, -68.52), COPPER_L, 8), ((43.65, -79.38), ICE, 8))
    for (lat, lon), col, width in series:
        pts = [(X(DAY + timedelta(days=i)), Y(day_len(lat, lon, DAY + timedelta(days=i)))) for i in range(n)]
        d.line(pts, fill=col + (int(255 * a),), width=width, joint="curve")
        px_, py_ = pts[-1]
        d.ellipse([px_ - 9, py_ - 9, px_ + 9, py_ + 9], fill=col + (int(255 * a),))
    F.ov.alpha_composite(lay)
    k = a * ease((t - 61.6) / 0.5)
    k2 = a * ease((t - 65.0) / 0.5)
    for (lat, lon), col, kk in (((63.75, -68.52), COPPER_L, k), ((43.65, -79.38), ICE, k2)):
        if (jan - DAY).days < n:
            yj = Y(day_len(lat, lon, jan))
            F.d.ellipse([X(jan) - 8, yj - 8, X(jan) + 8, yj + 8], fill=col + (int(255 * kk),))
    F.text((300, 1362), "Iqaluit +2h 45m by 31 Jan", INTER_B, 29, COPPER_L, k, shadow=0)
    F.text((800, 1362), "Toronto +56m", INTER_B, 29, ICE, k2, shadow=0)
    if n > span:
        for (lat, lon), col, name in (((63.75, -68.52), COPPER_L, "Iqaluit"), ((43.65, -79.38), ICE, "Toronto")):
            F.text((X(end) - 18, Y(day_len(lat, lon, end)) + 30), name, INTER_SB, 26, col, a * ease((t - 63.0) / 0.5), anchor="rm", shadow=0)
    F.text((X(date(2027, 5, 12)), Y(1440) + 32), "Alert: no sunset at all", INTER_SB, 26, STONE, a * ease((t - 60.0) / 0.6))
    F.text((175, Y(0) - 26), "Alert: no sunrise", INTER_SB, 26, STONE, a, anchor="lm")


def caption(F, t):
    for a_, b_, s in CAPTIONS:
        if a_ <= t <= b_:
            a = ease((t - a_) / 0.14) * ease((b_ - t) / 0.14) if a_ > 0 else ease((b_ - t) / 0.14)
            lines = s.split("\n")
            f = font(INTER_B, 46)
            bw = max(F.d.textlength(l, font=f) for l in lines) + 60
            bh = len(lines) * 58 + 30
            cy = 1498
            F.panel([W / 2 - bw / 2, cy - bh / 2, W / 2 + bw / 2, cy + bh / 2], a, alpha=240)
            for i, l in enumerate(lines):
                F.text((W // 2, cy - (len(lines) - 1) * 29 + i * 58), l, INTER_B, 46, PAPER, a, shadow=0)
            return


def chrome(F, S, wordmark=True):
    F.text((W // 2, 80), "warmsector.com", INTER_SB, 30, STONE, 0.95)
    if wordmark:
        F.ov.alpha_composite(S.wm_sm, (W // 2 - S.wm_sm.width // 2, 1626))
        F.text((W // 2, 1700), "NOAA solar geometry  \u00b7  NASA Blue Marble & Black Marble", INTER_M, 20, DIM, 0.9)


def sunset_of(name):
    lat, lon = SHOWN[name][:2]
    return times(lat, lon, DAY)[1]


def overlay(S, t, utc_min, cam, F, cover=False):
    if cover or t < 7.3:
        a = 1.0 if cover else ease((7.2 - t) / 0.4)
        F.text((W // 2, 170), "21 December 2026", INTER_SB, 34, GOLD, a)
        F.text((W // 2, 276), "Canada's shortest day.", GLOOCK, 92, PAPER, a, shadow=200)
        F.text((W // 2, 384), "And no day at all.", GLOOCK, 92, GOLD, a, shadow=200)
        k = a if cover else a * ease((t - 4.0) / 0.6)
        parallel(F, cam, POLAR_EDGE, k, GOLD, "No sunrise north of here", -104.0)
    if cover:
        return
    a = window(t, 7.4, 17.95)
    if a > 0:
        head(F, a, "Alert, Nunavut  \u00b7  82.5\u00b0N", "Dark at noon.", "the sun is 16\u00b0 below the horizon", big_size=124)
        place(F, cam, ALERT, -170, -120, "Alert", "no sunrise today", a * ease((t - 8.4) / 0.6), True, 32)
        dark_card(F, a * ease((t - 13.2) / 0.6), 1)
    a = window(t, 18.05, 24.7)
    if a > 0:
        head(F, a, "Inuvik, Northwest Territories", "No sun for a month.", "back in early January", big_size=96)
        place(F, cam, INUVIK, 150, -110, "Inuvik", "no sunrise today", a * ease((t - 19.0) / 0.6), True, 32)
        dark_card(F, a * ease((t - 19.6) / 0.6), 2)
    a = window(t, 24.8, 31.8)
    if a > 0:
        head(F, a, "Iqaluit, Nunavut  \u00b7  daylight today", "4h 20m", "sun up 9:22am  \u00b7  down 1:42pm EST")
        loc = utc_min - 300
        sr, ss = times(63.75, -68.52, DAY)
        up = sr <= utc_min <= ss
        place(F, cam, (63.75, -68.52), 190, 150, "Iqaluit", f"{fmt12(loc)} EST  \u00b7  {'sun up' if up else 'dark'}",
              a * ease((t - 25.6) / 0.5), up, 34)
    a = window(t, 31.9, 38.05)
    if a > 0:
        head(F, a, "Sunset across Canada  \u00b7  Eastern Time", fmt12(utc_min - 300), big_size=140)
        F.text((W // 2, 384), "Local clock times below. The east is on standard time;", INTER_SB, 26, STONE, a, shadow=230)
        F.text((W // 2, 422), "from Manitoba west, every province keeps one time all year", INTER_SB, 26, STONE, a, shadow=230)
        for name, dx, dy in (("Iqaluit", 120, -70), ("St. John's", -40, -110), ("Halifax", 60, 90), ("Ottawa", -150, 60),
                             ("Toronto", -60, 130), ("Winnipeg", -40, 120), ("Regina", -170, 80), ("Yellowknife", -60, -100)):
            lat, lon, off, zone, ss_s, len_s = SHOWN[name]
            ss = sunset_of(name)
            city(F, cam, name, dx, dy, f"{ss_s} \u00b7 {len_s}", a * ease((utc_min - ss + 12) / 10), True, 24)
    a = window(t, 38.1, 47.75)
    if a > 0:
        F.text((W // 2, 168), "Since 1 November, BC keeps summer time all year", INTER_SB, 31, GOLD, a)
        k1, k2 = ease((t - 43.2) / 0.5), ease((t - 45.6) / 0.5)
        F.text((290, 282), "5:16pm", GLOOCK, 112, PAPER, a * k1)
        F.text((790, 282), "4:16pm", GLOOCK, 112, STONE, a * k2)
        F.text((290, 378), "Vancouver sunset today", INTER_SB, 30, STONE, a * k1)
        F.text((790, 378), "a year ago, on PST", INTER_SB, 30, STONE, a * k2)
        F.text((W // 2, 430), "Same sun, same 8h 11m of light. Only the clock moved.", INTER_B, 29, COPPER_L,
               a * ease((t - 46.4) / 0.5))
        city(F, cam, "Whitehorse", -40, -120, "4:47pm \u00b7 5h 38m", a * ease((utc_min - sunset_of("Whitehorse") + 12) / 10), True, 27)
        city(F, cam, "Vancouver", 40, 120, "5:16pm \u00b7 8h 11m", a * ease((utc_min - sunset_of("Vancouver") + 12) / 10), True, 27)
        city(F, cam, "Yellowknife", 150, -60, "4:04pm \u00b7 4h 57m", a, True, 25)
        city(F, cam, "Calgary", 160, 40, "5:31pm \u00b7 7h 54m", a, True, 25)
    a = window(t, 48.0, 56.35)
    if a > 0:
        head(F, a, "Ottawa, the capital  \u00b7  daylight today", "8h 43m", "sun sets 4:22pm EST")
        city(F, cam, "Ottawa", 40, -130, "4:22pm \u00b7 8h 43m", a * ease((t - 48.6) / 0.5), True, 30)
        city(F, cam, "Montreal", 160, 60, "4:13pm \u00b7 8h 42m", a * ease((t - 49.6) / 0.5), False, 26)
        city(F, cam, "Toronto", -110, -150, "4:43pm \u00b7 8h 56m", a * ease((t - 51.0) / 0.5), True, 30)
        place(F, cam, SHOWN["Middle Island"][:2], -20, 150, "Canada's southern tip, Lake Erie", "5:03pm \u00b7 9h 09m",
              a * ease((t - 52.9) / 0.5), True, 30)
    a = window(t, 56.45, 67.25)
    if a > 0:
        head(F, a, "Solstice today at 3:50pm EST", "Then it turns.", big_size=112)
        F.text((W // 2, 390), "hours of daylight, from today to midsummer", INTER_M, 31, STONE, a)
        turn_chart(F, t, a)
    a = window(t, 67.3, CLOSE_T + 0.4)
    if a > 0:
        F.text((W // 2, 168), "21 December 2026  \u00b7  Canada", INTER_SB, 31, GOLD, a)
        F.text((W // 2, 268), "Hours of daylight", GLOOCK, 100, PAPER, a)
        F.text((W // 2, 376), "today.", GLOOCK, 100, GOLD, a)
        e = S.edges
        labels = ((9, 42.4, -81.2, "9 hours"), (8, (e[8] + e[9]) / 2, -84.0, "8 hours"), (7, (e[7] + e[8]) / 2, -100.0, "7 hours"),
                  (6, (e[6] + e[7]) / 2, -112.0, "6 hours"), (5, (e[5] + e[6]) / 2, -96.0, "5 hours"),
                  (4, (e[4] + e[5]) / 2, -112.0, "4 hours"), (0, 71.0, -96.0, "No sunrise"))
        for i, (h, lat, lon, txt) in enumerate(labels):
            k = a * ease((t - 68.0 - i * 0.55) / 0.4)
            x, y, vis = to_xy(lat, lon, cam)
            if vis <= 0:
                continue
            ci = {9: 0, 8: 1, 7: 2, 6: 3, 5: 4, 4: 5, 0: 7}[h]
            F.d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=BAND_COLOURS[ci] + (int(255 * k),),
                        outline=PAPER + (int(255 * k),), width=2)
            F.text((x + 18, y), txt, INTER_B, 34, PAPER, k, anchor="lm", shadow=235)


def close_scene(S, t, rt=None):
    a = ease((t - CLOSE_T) / 0.6)
    frame = Image.new("RGBA", (W, H), BG + (255,))
    ux, uy = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4))
    aura = np.exp(-((ux / 0.92) ** 2 + ((uy + 0.06) / 0.54) ** 2))
    ar = np.zeros((H // 4, W // 4, 4), np.uint8)
    ar[..., 0], ar[..., 1], ar[..., 2] = 178, 114, 112
    ar[..., 3] = np.clip(aura * 32 * a, 0, 255).astype(np.uint8)
    frame.alpha_composite(Image.fromarray(ar).resize((W, H), Image.BILINEAR))
    F = Frame()
    F.text((W // 2, 218), "Every sunrise and sunset of your year", INTER_M, 34, STONE, a, shadow=0)
    F.text((W // 2, 312), "A year of skies.", GLOOCK, 100, PAPER, a, shadow=0)
    pw = 860
    z = 1.0 + 0.04 * ease((t - CLOSE_T) / 8.0)
    sw, sh = S.print_im.size
    crop = S.print_im.crop((int((sw - sw / z) / 2), int((sh - sh / z) / 2), int((sw + sw / z) / 2), int((sh + sh / z) / 2)))
    im = crop.resize((pw, pw), Image.LANCZOS)
    msk = Image.new("L", (pw, pw), 0)
    ImageDraw.Draw(msk).rounded_rectangle([0, 0, pw - 1, pw - 1], 16, fill=int(255 * a))
    frame.paste(im, ((W - pw) // 2, 400), msk)
    F.text((W // 2, 1310), "You give the place and the year.", INTER_SB, 38, STONE, a, shadow=0)
    F.text((W // 2, 1376), "warmsector.com", INTER_B, 46, COPPER_L, a, shadow=0)
    wm = S.wm_lg.copy()
    wm.putalpha(wm.getchannel("A").point(lambda v: int(v * a)))
    F.ov.alpha_composite(wm, (W // 2 - wm.width // 2, 1626))
    caption(F, t if rt is None else rt)
    frame.alpha_composite(F.ov)
    return frame


def scene_state(t, cover=False):
    cam = keyed(CAM_KEYS, 0.0 if cover else t)
    if cover:
        return cam, utc(17, 40)
    if 25.3 <= t <= 31.0:   # Iqaluit's day passes at an even pace
        return cam, utc(14, 0) + (t - 25.3) / 5.7 * (utc(18, 52) - utc(14, 0))
    if 32.0 <= t <= 44.0:   # sunset sweeps the country at an even pace in each stretch
        return cam, keyed(TIME_KEYS, t, lambda x: x)[0]
    return cam, keyed(TIME_KEYS, t)[0]


def map_scene(S, t, cover=False, rt=None):
    cam, utc_min = scene_state(t, cover)
    bands = 0.0 if cover else ease((t - 67.3) / 0.6)
    rgb = S.base(t, utc_min, cam, bands=bands, sweep=ease((t - 67.6) / 3.6))
    if not cover:
        dim = window(t, 56.5, 67.4, 0.6)
        rgb *= 1 - 0.35 * dim
    rgb = rgb * (1 - S.scrim) + np.array(BG, np.float32) * S.scrim
    rgb = np.clip(rgb + S.grain, 0, 255).astype(np.uint8)
    frame = Image.fromarray(rgb).convert("RGBA")
    F = Frame()
    overlay(S, t, utc_min, cam, F, cover)
    if not cover:
        caption(F, t if rt is None else rt)
    chrome(F, S)
    frame.alpha_composite(F.ov)
    return frame


def render_frame(S, rt):
    t = tau(rt)
    if t < CLOSE_T:
        return map_scene(S, t, rt=rt).convert("RGB")
    if t < CLOSE_T + 0.7:
        return Image.blend(map_scene(S, t, rt=rt), close_scene(S, t, rt), ease5((t - CLOSE_T) / 0.7)).convert("RGB")
    return close_scene(S, t, rt).convert("RGB")


# ---- sound -------------------------------------------------------------
def build_audio(out_wav):
    raw = subprocess.run([FF, "-v", "error", "-i", VOICE, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    voice = np.frombuffer(raw, np.float32).astype(np.float64)
    n = int(DURATION * SR)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]
    speaking = voice[np.abs(voice) > 0.06 * np.abs(voice).max()]
    voice *= 10 ** (-16 / 20) / (np.sqrt(np.mean(speaking ** 2)) + 1e-9)

    t = np.arange(n) / SR
    pad = np.zeros((n, 2))
    chords = [(174.61, 220.00, 261.63, 329.63, 392.00), (196.00, 246.94, 293.66, 392.00),
              (220.00, 261.63, 329.63, 440.00, 523.25), (174.61, 220.00, 261.63, 329.63, 392.00)]
    step = 9.0
    last = int(DURATION / step)
    for i in range(last + 1):
        freqs = chords[i % 4] if i < last else (261.63, 329.63, 392.00, 523.25, 659.25)
        j0, j1 = int(i * step * SR), min(n, int((i * step + step + 1.0) * SR))
        if j1 - j0 < SR:
            continue
        lt = np.arange(j1 - j0) / SR
        env = np.sin(np.pi * np.clip(lt / (step + 1.0), 0, 1)) ** 0.85
        for fi, f in enumerate(freqs):
            det = 0.003 * (fi - 2)
            for ch, sign in ((0, -1), (1, 1)):
                pad[j0:j1, ch] += env * 0.25 / len(freqs) * (np.sin(2 * np.pi * f * (1 + sign * det) * lt)
                                                             + 0.16 * np.sin(4 * np.pi * f * (1 + sign * det) * lt))
    pad = sosfilt(butter(4, 920.0, btype="low", fs=SR, output="sos"), pad, axis=0)
    pad *= (np.clip(t / 0.3, 0, 1) * np.clip((DURATION - t) / 2.0, 0, 1))[:, None]
    pad /= np.abs(pad).max() + 1e-9

    active = (np.abs(voice) > 0.02).astype(np.float32)
    env = gaussian_filter(active[::480].astype(np.float64), 30)
    env = np.interp(np.arange(n), np.arange(len(env)) * 480, np.clip(env * 1.6, 0, 1))
    bed = pad * (0.20 - 0.13 * env)[:, None]
    bed[int((CLOSE_T + SHIFT) * SR):] *= 1.25
    mix = np.tanh((voice[:, None] + bed) * 0.96) / np.tanh(0.96) * 0.9
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((mix * 32767).astype("<i2").tobytes())


# ---- outputs -------------------------------------------------------------
def render_chunk(ci, nc, out, step=1):
    S = World()
    f0, f1 = N_FRAMES * ci // nc, N_FRAMES * (ci + 1) // nc
    proc = subprocess.Popen(
        [FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS / step), "-i", "-",
         "-vf", f"fps={FPS},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "14", "-frames:v", str(f1 - f0), out], stdin=subprocess.PIPE)
    for fi in range(f0, f1, step):
        proc.stdin.write(render_frame(S, fi / FPS).tobytes())
        if (fi - f0) % 60 == 0:
            print(f"[{ci}] {fi - f0}/{f1 - f0}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"chunk {ci} failed")


def encode(out_mp4, parts):
    lst = os.path.join(HERE, "_segs.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p).replace(os.sep, '/')}'\n")
    wav = os.path.join(HERE, "_audio.wav")
    build_audio(wav)
    log = os.path.join(HERE, "_pass")
    common = ["-c:v", "libx264", "-preset", "slow", "-b:v", "1500k", "-maxrate", "2600k", "-bufsize", "5200k",
              "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
              "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-passlogfile", log]
    concat = [FF, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst]
    subprocess.run(concat + common + ["-pass", "1", "-an", "-f", "null", "-"], check=True, cwd=HERE)
    subprocess.run(concat + ["-i", wav, "-map", "0:v", "-map", "1:a"] + common
                   + ["-pass", "2", "-af", "loudnorm=I=-14:TP=-2:LRA=11,alimiter=limit=0.84:level=false", "-c:a", "aac",
                      "-b:a", "160k", "-ar", str(SR), "-t", str(DURATION), "-movflags", "+faststart", out_mp4],
                   check=True, cwd=HERE)
    for p in os.listdir(HERE):
        if p.startswith(("_segs", "_pass", "_audio")):
            os.remove(os.path.join(HERE, p))


def check_sheet(frames, path, cols=4):
    tw, th, pad = 360, 640, 12
    rows = math.ceil(len(frames) / cols)
    sheet = Image.new("RGB", (tw * cols + pad * (cols + 1), th * rows + pad * (rows + 1)), (90, 90, 90))
    for i, im in enumerate(frames):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (pad + c * (tw + pad), pad + r * (th + pad)))
    sheet.save(path, quality=92)


SHEET_T = (1.0, 6.0, 11.0, 16.5, 22.0, 26.0, 29.5, 33.5, 37.5, 43.5, 46.0, 48.5, 52.5, 66.5, 72.5, 79.5)


def main():
    args = sys.argv[1:]
    verify()
    if args[:1] == ["--chunk"]:
        render_chunk(int(args[1]), int(args[2]), args[3], int(args[4]) if len(args) > 4 else 1)
        return
    if args[:1] == ["--join"]:
        import glob
        parts = sorted(glob.glob(os.path.join(args[1], "**", "p[0-9][0-9].mp4"), recursive=True), key=os.path.basename)
        assert [os.path.basename(p) for p in parts] == [f"p{i:02d}.mp4" for i in range(len(parts))], parts
        out = args[2] if len(args) > 2 else os.path.join(HERE, "solstice-sunset-ca-v2-ig.mp4")
        encode(out, parts)
        print(f"Saved {out} ({os.path.getsize(out) / 1048576:.2f} MiB)")
        return
    S = World()
    if args[:1] == ["--stills"]:
        out = args[1]
        os.makedirs(out, exist_ok=True)
        ims = []
        for a in (args[2:] or SHEET_T):
            im = render_frame(S, float(a))
            im.save(os.path.join(out, f"t{float(a):05.1f}.jpg"), quality=90)
            ims.append(im)
        check_sheet(ims, os.path.join(out, "sheet.jpg"))
        return
    if args[:1] == ["--cover"]:
        map_scene(S, 0.0, cover=True).convert("RGB").save(os.path.join(HERE, "cover-ca-v2.jpg"), quality=94)
        check_sheet([render_frame(S, t) for t in SHEET_T], os.path.join(HERE, "check-sheet-ca-v2.jpg"))
        return


if __name__ == "__main__":
    main()
