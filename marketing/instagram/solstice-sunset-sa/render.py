"""render.py: South America solstice Reel (21 December 2026), drawn on a globe, one script for picture and sound.

    py marketing/instagram/solstice-sunset-sa/render.py --stills OUTDIR 1 9 17   # look at frames
    py marketing/instagram/solstice-sunset-sa/render.py --chunk I N OUT.mp4        # one part (GitHub runners)
    py marketing/instagram/solstice-sunset-sa/render.py --join DIR [OUT.mp4]       # parts + voice -> mp4
    py marketing/instagram/solstice-sunset-sa/render.py --cover                    # cover and check sheet
    py marketing/instagram/solstice-sunset-sa/render.py --words                    # voice/full_take.wav -> voice/words.json

Built on the Canada v2 engine (../solstice-sunset-ca/v2/render.py): an orthographic globe, NOAA's sun per pixel.
It is summer here, so no snow and no sea ice. The voice is voice/full_take.wav (Gemini TTS, Sulafat); its word
timings (voice/words.json) place every scene and caption, so a new take only needs --words and a re-render.
Every figure on screen is in SHOWN and checked by verify() against sun.py (to the minute, as timeanddate.com
shows them; each was also checked there for 21 Dec 2026).

Data (not in git, fetch() gets them): NASA GIBS WMS, EPSG:4326. blue.png/black.png: lat -60..15, lon -95..-25,
4800 x 5143. blue_world.png/black_world.png: the whole world, 8192 x 4096 (the far side of the globe).
"""
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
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
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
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
VOICE = os.path.join(HERE, "voice/full_take.wav")
WORDS = os.path.join(HERE, "voice/words.json")

FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30
SR = 48000
DAY = date(2026, 12, 21)

HI = dict(lon0=-95.0, lon1=-25.0, lat0=-60.0, lat1=15.0, w=4800, h=5143)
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

# name: (lat, lon, utc offset h, zone, sunset, daylight), 21 December 2026, local clock time (timeanddate.com).
# Argentina, Brazil (Brasilia time; no daylight saving in 2026), Paraguay are UTC-3 standard time; continental Chile
# is on summer time (CLST, UTC-3); Venezuela UTC-4; Peru, Ecuador, Colombia UTC-5.
SHOWN = {
    "Natal": (-5.795, -35.209, -3, "BRT", "5:32pm", "12h 28m"),
    "Brasília": (-15.794, -47.882, -3, "BRT", "6:41pm", "13h 04m"),
    "Rio de Janeiro": (-22.907, -43.173, -3, "BRT", "6:37pm", "13h 33m"),
    "São Paulo": (-23.551, -46.633, -3, "BRT", "6:52pm", "13h 36m"),
    "Asunción": (-25.264, -57.576, -3, "PYT", "7:40pm", "13h 43m"),
    "Buenos Aires": (-34.604, -58.382, -3, "ART", "8:06pm", "14h 29m"),
    "Santiago": (-33.449, -70.669, -3, "CLST", "8:52pm", "14h 22m"),
    "Lima": (-12.046, -77.043, -5, "PET", "6:31pm", "12h 50m"),
    "Quito": (-0.180, -78.468, -5, "ECT", "6:16pm", "12h 08m"),
    "Bogotá": (4.711, -74.072, -5, "COT", "5:50pm", "11h 52m"),
    "Caracas": (10.480, -66.900, -4, "VET", "6:11pm", "11h 31m"),
    "Punta Arenas": (-53.163, -70.917, -3, "CLST", "10:10pm", "16h 58m"),
    "Ushuaia": (-54.801, -68.303, -3, "ART", "10:11pm", "17h 20m"),
}
GALLINAS = (12.458, -71.667)        # Colombia's northern tip, the continent's northernmost point: 11h 24m (sun.py)
MIDNIGHT_SUN = -65.73               # south of here the sun does not set today (sun.py, lon -60)
TROPIC = -23.436

# ---- timing: the script's paragraphs, found in the take's word timings -------------------------------
# (signature words that open the paragraph, caption chunks)
SCRIPT = [
    ("today south america", ["Today, South America has its\nlongest day of the year.", "And, right at the top,\nits shortest."]),
    ("in ushuaia", ["In Ushuaia, at the bottom of Argentina,\nthe sun sets at 10:11 at night.",
                    "17 hours and 20 minutes of light.", "And even at midnight,\nit never gets fully dark."]),
    ("in sao paulo", ["In São Paulo, right on\nthe Tropic of Capricorn,", "the noon sun is almost\nexactly overhead.",
                      "Shadows all but disappear."]),
    ("on the equator", ["On the equator, in Quito,\nit's an ordinary day.", "Just over 12 hours of light,\nthe same as any other."]),
    ("and in caracas", ["And in Caracas, it's the\nshortest day of the year.", "11 and a half hours,\nnearly 6 less than Ushuaia."]),
    ("now watch", ["Now watch the sun set.", "It leaves Brazil's north-east corner first,",
                   "and takes nearly 5 hours\nto reach Tierra del Fuego."]),
    ("natal and", ["Natal and Ushuaia share a clock.", "Yet Natal's sun sets at half past five,\nand Ushuaia's after ten."]),
    ("brasilia the", ["Brasília, the capital, gets\n13 hours and 4 minutes.", "Buenos Aires, 14 and a half."]),
    ("from tomorrow", ["From tomorrow, the north starts\ngaining light again,", "and the south starts giving it back.",
                       "By the end of January, Ushuaia\nhas an hour and a half less."]),
    ("so here", ["So here is the whole continent\nin hours of daylight:", "from 11 at the top,\nto 17 at the bottom."]),
    ("every sunrise", ["Every sunrise and sunset of your\nyear, on one print. From Warm Sector."]),
]
# before the take exists: (start, end) per paragraph, about 2.6 words a second and a second between paragraphs
GUESS = [(0.0, 4.8), (5.8, 17.0), (18.0, 25.6), (26.6, 32.4), (33.4, 39.6), (40.6, 47.6), (48.6, 54.8),
         (55.8, 61.0), (62.0, 71.0), (72.0, 78.0), (79.0, 84.0)]


OPEN = 3.0        # the cold open: a whole day spins past, then the two numbers land; the voice starts here
SPIN_END = 2.1


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", "", s)


def load_timing():
    """Paragraph (start, end) and caption (start, end, text) in video seconds, from voice/words.json."""
    if not os.path.exists(WORDS):
        paras, words = [(a + OPEN, b + OPEN) for a, b in GUESS], None
    else:
        words = [(a + OPEN, b + OPEN, norm(w)) for a, b, w in json.load(open(WORDS, encoding="utf-8"))]
        toks = [w for _, _, w in words]
        starts, i = [], 0
        for sig, _ in SCRIPT:
            sg = sig.split()
            j = next(k for k in range(i, len(toks)) if toks[k:k + len(sg)] == sg)
            starts.append(j)
            i = j + 1
        bounds = starts + [len(words)]
        paras = [(words[a][0], words[b - 1][1]) for a, b in zip(bounds, bounds[1:])]
    caps = []
    for pi, (_, chunks) in enumerate(SCRIPT):
        p0, p1 = paras[pi]
        if words is None:
            n = [len(c.split()) for c in chunks]
            acc = np.cumsum([0] + n) / sum(n)
            edges = [p0 + (p1 - p0) * f for f in acc]
            for k, c in enumerate(chunks):
                caps.append((edges[k], edges[k + 1] - 0.2, c))
        else:
            a, b = bounds[pi], bounds[pi + 1]
            n = [len(c.split()) for c in chunks]
            acc = np.cumsum([0] + n) / sum(n)
            idx = [a + int(round(f * (b - a))) for f in acc]
            for k, c in enumerate(chunks):
                i0, i1 = idx[k], max(idx[k] + 1, idx[k + 1])
                caps.append((words[i0][0], words[min(i1, b) - 1][1] + 0.2, c))
    for k in range(len(caps) - 1):   # no overlaps
        caps[k] = (caps[k][0], min(caps[k][1], caps[k + 1][0] - 0.1), caps[k][2])
    return paras, caps


P, CAPTIONS = load_timing()
CLOSE_T = P[10][0] - 0.5
DURATION = round(P[10][1] + 2.4, 2)
N_FRAMES = int(round(DURATION * FPS))


DELAY = {1: 1.0, 6: 0.8, 7: 0.9}    # Natal/Ushuaia's last line lands late in its paragraph: Brasilia waits a little


def S_(i):
    """Scene i runs from a little before paragraph i to a little before paragraph i + 1."""
    return P[i][0] - 0.35 + DELAY.get(i, 0.0)


def E_(i):
    return S_(i + 1) if i + 1 < len(P) else DURATION


_WORDS = ([(a + OPEN, norm(w)) for a, b, w in json.load(open(WORDS, encoding="utf-8"))] if os.path.exists(WORDS) else [])


def at(word, after, guess=1.5):
    """When the take says this word (first time after `after`); a guess before the take exists."""
    return next((a for a, w in _WORDS if a >= after and w == word), after + guess)


def utc(h, m=0):
    return h * 60 + m


# per scene: (camera at start, camera at end, utc at start, utc at end); camera = (lon, lat, radius px)
SCENES = [
    ((-62.0, -30.0, 590.0), (-61.0, -30.6, 650.0), utc(19, 30), utc(19, 40)),       # 0 opener
    ((-68.8, -54.2, 2560.0), (-68.2, -54.6, 2840.0), utc(21, 50), utc(25, 50)),     # 1 Ushuaia, sun sets 01:11 UTC
    ((-46.3, -22.9, 2760.0), (-47.0, -23.4, 3040.0), utc(14, 10), utc(16, 0)),      # 2 Sao Paulo, noon 15:04 UTC
    ((-78.9, -0.5, 2460.0), (-78.4, -0.8, 2720.0), utc(21, 50), utc(23, 40)),       # 3 Quito, sun sets 23:16 UTC
    ((-69.3, 8.9, 2260.0), (-68.8, 8.6, 2500.0), utc(20, 50), utc(22, 40)),         # 4 Caracas, sun sets 22:11 UTC
    ((-59.0, -21.5, 800.0), (-60.0, -23.0, 885.0), utc(20, 10), utc(25, 30)),       # 5 the sweep: a slow push in
    ((-60.0, -23.0, 885.0), (-60.4, -23.0, 905.0), utc(25, 30), utc(25, 40)),       # 6 Natal and Ushuaia
    ((-51.8, -24.8, 1730.0), (-52.7, -25.6, 1900.0), utc(20, 40), utc(21, 50)),     # 7 Brasilia, Buenos Aires
    ((-60.0, -24.0, 855.0), (-60.5, -24.0, 875.0), utc(19, 0), utc(19, 0)),         # 8 then it turns
    ((-59.5, -23.0, 815.0), (-60.3, -23.0, 850.0), utc(17, 0), utc(17, 0)),         # 9 bands
]
MOVE = 1.7   # seconds to fly between scenes


def sun_keys():
    """Per scene, (video seconds, UTC minutes): the sun lands on the words that describe it. Eased between keys,
    so it settles on each one (sunset in Ushuaia, noon in Sao Paulo); the sweep runs at an even pace."""
    K = {i: [(S_(i) + (MOVE if i else 0.0), sc[2]), (E_(i), sc[3])] for i, sc in enumerate(SCENES)}
    p = [a for a, _ in P]
    K[1] = [(S_(1) + MOVE, utc(24, 30)), (at("11", p[1]), utc(25, 11)), (at("17", p[1]), utc(25, 32)),
            (at("midnight", p[1]), utc(27, 0)), (E_(1), utc(27, 6))]
    K[2] = [(S_(2) + MOVE, utc(13, 40)), (at("overhead", p[2]), utc(15, 4)), (E_(2), utc(15, 7))]
    K[3] = [(S_(3) + MOVE, utc(21, 40)), (E_(3), utc(23, 4))]
    K[4] = [(S_(4) + MOVE, utc(21, 32)), (at("hours", p[4] + 3.0), utc(22, 11)), (E_(4), utc(22, 24))]
    K[5] = [(S_(5) + MOVE, utc(20, 14)), (at("brazils", p[5]), utc(20, 33)), (at("fuego", p[5]), utc(25, 11)),
            (E_(5), utc(25, 22))]
    return K


SUN_LINEAR = {(5, 1)}    # (scene, segment) that runs at an even pace
MAP_CY = 930


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease5(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, u):
    return tuple(p + (q - p) * u for p, q in zip(a, b))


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


def day_len(lat, lon=-60.0, day=DAY):
    """Minutes of daylight, 0 in polar night and 1440 in polar day."""
    try:
        sr, ss = times(lat, lon, day)
        return ss - sr
    except ValueError:
        doy = (day - date(day.year, 1, 1)).days
        dec = -23.44 * math.cos(2 * math.pi * (doy + 10) / 365)
        return 1440.0 if (lat < 0) == (dec < 0) else 0.0


def verify():
    def mins(s):
        h, m = s[:-2].split(":")
        return (int(h) % 12) * 60 + int(m) + (720 if s.endswith("pm") else 0)

    bad = []
    for name, (lat, lon, off, _z, ss_s, len_s) in SHOWN.items():
        sr, ss = times(lat, lon, DAY)
        h, m = len_s.split("h ")
        for label, shown, calc in (("set", mins(ss_s), ss + off * 60), ("light", int(h) * 60 + int(m[:-1]), ss - sr)):
            if abs(shown - calc) > 1.5:
                bad.append(f"{name} {label}: shown {shown}, computed {calc:.1f}")
    assert not bad, bad
    U, BA, CA = SHOWN["Ushuaia"][:2], SHOWN["Buenos Aires"][:2], SHOWN["Caracas"][:2]
    jan = date(2027, 1, 31)
    assert abs(day_len(*U, jan) - day_len(*U) + 95) < 2       # -1h 35m by 31 Jan
    assert abs(day_len(*BA, jan) - day_len(*BA) + 40) < 2     # -40m
    assert abs(day_len(*CA, jan) - day_len(*CA) - 10) < 2     # +10m
    assert abs(day_len(*GALLINAS) - 684) < 1.5                # 11h 24m
    assert day_len(MIDNIGHT_SUN - 0.05) == 1440 and day_len(MIDNIGHT_SUN + 0.05) < 1440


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
                print("fetching", p, flush=True)
                urllib.request.urlretrieve(base + q, p)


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


def geoms(g):
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        yield list(p.exterior.coords), [list(h.coords) for h in p.interiors]


def in_sa(ext):
    """French Guiana is part of France in Natural Earth: keep any polygon whose middle is in South America."""
    xs, ys = zip(*ext)
    x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return -82 < x < -34 and -57 < y < 13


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
        sa_recs = [r for r in countries if r.attributes["CONTINENT"] == "South America" or r.attributes["NAME"] == "France"]
        canada = [p for r in sa_recs for p in geoms(r.geometry) if in_sa(p[0])]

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
            soft = gaussian_filter(can.astype(np.float32), 2.5 * g["ppd"])
            can = np.maximum(can, np.clip(soft * 1.6, 0, 255)).astype(np.uint8)
            lk = raster(g, lakes)
            land[lk > 0] = 0
            can[lk > 0] = 0
            coast = cv2.morphologyEx(land, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            layers = {"day": day, "lights": (lights * 255).astype(np.uint8),
                      "glow": np.clip(glow * 255 * 1.6, 0, 255).astype(np.uint8),
                      "land": land, "canada": can, "coast": coast}
            if key == "hi":
                bl = Image.new("L", (g["w"], g["h"]), 0)
                d = ImageDraw.Draw(bl)
                for ring, _h in canada:     # country borders (the coast is drawn separately)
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

        # whole-hour daylight edges: latitude where the day is exactly h hours long (longer to the south)
        self.edges = {}
        for h in BAND_H:
            lo, hi = -60.0, 15.0     # lo: longer than h, hi: shorter
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if day_len(mid) > h * 60 else (lo, mid)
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

    def base(self, t, utc_min, cam, bands=0.0, sweep=1.0, boost=0.0):
        lon0, lat0, R = cam
        xs = np.arange(W, dtype=np.float32) + 0.5
        ys = np.arange(H, dtype=np.float32) + 0.5
        lat, lon, rho, Z = inverse(cam, xs, ys)
        level = "hi" if R * math.pi / 180 > HI["ppd"] / 1.6 else "hi2"
        S = self.sample(lat, lon, level)
        day = S["day"]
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
        far = min(1.0, max(0.7, (R - 500.0) / 1500.0))
        lobes = far * (((d2 ** 9) * (0.28 + 0.72 * sday))[..., None] * np.array((20, 28, 52), np.float32)
                 + ((d1 ** 14) * (0.14 + 0.5 * sday + 0.35 * twi))[..., None] * np.array((60, 40, 46), np.float32)
                 + ((d1 ** 46) * (0.08 + 0.4 * sday + 0.75 * twi))[..., None] * np.array((150, 94, 84), np.float32)
                 + ((d1 ** 135) * (0.05 + 0.25 * sday + 0.95 * twi))[..., None] * np.array((226, 184, 156), np.float32))
        lobes = lobes * np.clip(Z[1::2, 1::2] * 3.0 - 0.6, 0, 1)[..., None]    # the wave pattern squashes at the limb
        sea = sea + lobes + np.exp(-((a2 + 0.15) / 0.7) ** 2)[..., None] * np.array((54, 26, 22), np.float32)
        # summer sea: the swell itself shows in daylight (light crests, darker troughs) and the sun glints off it
        ripple = np.clip(nxv * -0.9 + nyv * 1.1, -0.6, 0.6)      # lit and shaded faces of the small waves
        sea = sea * (1.0 + (0.22 * ripple * (0.25 + 0.75 * sday) * np.clip(Z[1::2, 1::2] * 3.0 - 0.8, 0, 1))[..., None])
        glint = (d1 ** 320 * 0.85 + d2 ** 160 * 0.3) * sday * (0.55 + 0.45 * far)
        glint = glint * np.clip(Z[1::2, 1::2] * 3.0 - 0.9, 0, 1)    # no glare piling up at the limb

        sea = sea + glint[..., None] * np.array((255, 246, 228), np.float32)
        sea = cv2.resize(sea.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

        df = np.clip((alt + 0.85) / 3.4, 0, 1)
        df = df * df * (3 - 2 * df)
        land_rgb = (day * 0.15 + np.array((17, 15, 30), np.float32)) * (1 - df) + day * (0.84 + 0.26 * df) * df
        land_rgb += np.exp(-((alt + 0.35) / 1.15) ** 2) * np.array((66, 33, 23), np.float32)
        on = np.clip((-alt + 0.05) / 1.75, 0, 1)
        on = on * on * (3 - 2 * on)
        strength = on * (0.35 + 0.65 * can)
        lights = strength * (S["glow"][..., None] / 255.0 * np.array((230, 146, 76), np.float32) * 1.4
                             + S["lights"][..., None] / 255.0 * np.array((255, 232, 190), np.float32) * 1.7)
        land_rgb += lights * (1.0 + 0.7 * boost)
        # everywhere that is not South America steps back
        grey = (land_rgb @ np.array((0.299, 0.587, 0.114), np.float32))[..., None]
        outside = (grey * 0.55 + land_rgb * 0.45) * 0.55 + np.array((14, 13, 26), np.float32) * 0.45
        land_rgb = land_rgb * can + outside * (1 - can)

        if bands > 0.001:
            e = self.edges
            idx = np.zeros(lat.shape, np.int64)
            for h in BAND_H:
                idx += (lat > e[h]).astype(np.int64)
            cols = np.array(BAND_COLOURS, np.float32)[idx]
            shade = 0.80 + 0.22 * (day @ np.array((0.299, 0.587, 0.114), np.float32))[..., None] / 255.0
            pxdeg = R * math.pi / 180
            line = np.zeros(lat.shape, np.float32)
            for h in BAND_H:
                line += np.exp(-((lat - e[h]) * pxdeg / 1.6) ** 2)
            line = np.clip(line, 0, 1)[..., None]
            banded = cols * shade * (1 - 0.55 * line) + np.array(PAPER, np.float32) * 0.55 * line
            front = -58.0 + 74.0 * sweep    # the bands roll in from the south
            shown = np.clip((front - lat) * 0.8, 0, 1)[..., None]
            k = can * shown * bands
            land_rgb = land_rgb * (1 - k) + banded * k
            land_rgb = land_rgb * (1 - 0.45 * (1 - can) * bands)
            sea = sea * (1 - 0.34 * bands) + np.array((34, 30, 62), np.float32) * 0.34 * bands

        rgb = sea * (1 - land) + land_rgb * land
        if boost > 0.001:    # the cities glow as the dark reaches them
            small = cv2.resize((lights * land).astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            bloom = cv2.GaussianBlur(small, (0, 0), 5) * 1.3 + cv2.GaussianBlur(small, (0, 0), 16) * 1.6
            rgb = rgb + cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR) * boost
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


# whole-hour bands: index 0 is the longest day (south of the 17 hour edge), 6 is 11-12 hours; gold to night violet
BAND_H = (17, 16, 15, 14, 13, 12, 11)
BAND_COLOURS = [(246, 212, 142), (238, 178, 120), (214, 128, 112), (150, 108, 154), (86, 104, 172),
                (92, 82, 158), (66, 58, 124), (38, 33, 70)]


COUNT = 0.9    # seconds a big number takes to roll up to its value


def counted(big, x):
    """The big number part way through rolling up (x 0..1): it starts at 60% and eases into place."""
    if x >= 1:
        return big
    u = 0.6 + 0.4 * (1 - (1 - max(0.0, x)) ** 3)
    m = re.fullmatch(r"(\d+)h (\d+)m(.*)", big)
    if m:
        v = int(round((int(m[1]) * 60 + int(m[2])) * u))
        return f"{v // 60}h {v % 60:02d}m{m[3]}"
    m = re.match(r"(\d+)(\.\d+)?(.*)", big)
    dp = len(m[2]) - 1 if m[2] else 0
    return f"{float(m[1] + (m[2] or '')) * u:.{dp}f}{m[3]}"


def punch(t, t0):
    """Size factor: a small swell as a number lands."""
    p = (t - t0 - COUNT) / 0.32
    return 1.0 + 0.075 * math.sin(math.pi * p) if 0 < p < 1 else 1.0


def head(F, a, kicker, big, sub=None, big_size=150, big_fill=PAPER, t=None, t0=None, sub_size=33):
    F.text((W // 2, 168), kicker, INTER_SB, 31, GOLD, a)
    if t0 is not None:
        big, big_size = counted(big, (t - t0) / COUNT), int(round(big_size * punch(t, t0)))
    F.text((W // 2, 282), big, GLOOCK, big_size, big_fill, a)
    if sub:
        F.text((W // 2, 388), sub, INTER_SB, sub_size, PAPER, a, shadow=235)


def turn_chart(F, t, a, t0):
    """Daylight from today to the June solstice: Ushuaia, Buenos Aires, Caracas, drawn as the voice reaches them."""
    if a <= 0.02:
        return
    F.panel([60, 500, 1020, 1400], a, alpha=238, radius=18)
    x0, x1, y0, y1 = 150, 880, 590, 1250
    lo_h, hi_h = 6, 18

    def Y(mins):
        return y1 - (mins / 60 - lo_h) / (hi_h - lo_h) * (y1 - y0)

    for h in (6, 9, 12, 15, 18):
        F.d.line([(x0, Y(h * 60)), (x1, Y(h * 60))], fill=PAPER + (int(34 * a),), width=1)
        F.text((x0 - 18, Y(h * 60)), f"{h}h", INTER_M, 26, DIM, a, anchor="rm", shadow=0)
    end = date(2027, 6, 21)
    span = (end - DAY).days

    def X(d):
        return x0 + (d - DAY).days / span * (x1 - x0)

    for lab, d in (("today", DAY), ("Feb", date(2027, 2, 1)), ("Apr", date(2027, 4, 1)), ("21 Jun", end)):
        F.text((X(d), y1 + 36), lab, INTER_M, 26, DIM, a, shadow=0)
    jan = date(2027, 1, 31)
    F.d.line([(X(jan), y0 - 10), (X(jan), y1)], fill=GOLD + (int(110 * a),), width=2)
    F.text((X(jan), y0 - 30), "31 Jan", INTER_SB, 25, GOLD, a, shadow=0)
    grow = ease((t - t0 - 1.4) / 7.0)
    n = max(2, int(span * grow) + 1)
    U, BA, CA = SHOWN["Ushuaia"][:2], SHOWN["Buenos Aires"][:2], SHOWN["Caracas"][:2]
    series = ((U, COPPER_L, 8, "Ushuaia"), (BA, STONE, 6, "Buenos Aires"), (CA, ICE, 8, "Caracas"))
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for (lat, lon), col, width, _n in series:
        pts = [(X(DAY + timedelta(days=i)), Y(day_len(lat, lon, DAY + timedelta(days=i)))) for i in range(n)]
        d.line(pts, fill=col + (int(255 * a),), width=width, joint="curve")
        px_, py_ = pts[-1]
        d.ellipse([px_ - 9, py_ - 9, px_ + 9, py_ + 9], fill=col + (int(255 * a),))
    F.ov.alpha_composite(lay)
    # each line's name rides at its head; at the end it rests just right of the line
    for (lat, lon), col, _w, name in series:
        dd = DAY + timedelta(days=n - 1)
        F.text((X(dd) + 18, Y(day_len(lat, lon, dd))), name, INTER_B, 27, col, a, anchor="lm", shadow=0)
    # the 31 January change, as the voice says it
    if (jan - DAY).days < n:
        k = a * ease((t - t0 - 4.0) / 0.5)
        for (lat, lon), col, txt, dx, dy in ((U, COPPER_L, "\u22121h 35m", 22, -34), (CA, ICE, "+10m", -16, 34)):
            yj = Y(day_len(lat, lon, jan))
            F.d.ellipse([X(jan) - 10, yj - 10, X(jan) + 10, yj + 10], fill=col + (int(255 * k),), outline=BG + (int(255 * k),), width=3)
            F.text((X(jan) + dx, yj + dy), txt, INTER_B, 30, col, k, anchor="lm" if dx > 0 else "rm", shadow=0)
    F.text((W // 2, 1352), "The north gains light; the south gives it back.", INTER_SB, 28, STONE, a * ease((t - t0 - 2.0) / 0.6), shadow=0)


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


SWEEP = {"Natal": (-60, -110), "Brasília": (120, -40), "Rio de Janeiro": (60, 110), "Caracas": (110, 80),
         "Bogotá": (-130, 70), "Quito": (-110, 90), "Lima": (-110, 70), "Asunción": (130, 30),
         "Buenos Aires": (140, 50), "Santiago": (-130, 20), "Ushuaia": (170, -50)}


def gmt(utc_min):
    m = int(round(utc_min)) % 1440
    return f"{m // 60:02d}:{m % 60:02d} GMT"


def gmt_of(name):
    """The GMT of a place's shown sunset, from its local clock time and offset."""
    hm, ap = SHOWN[name][4][:-2], SHOWN[name][4][-2:]
    h, m = (int(x) for x in hm.split(":"))
    return gmt((h % 12 + (12 if ap == "pm" else 0)) * 60 + m - SHOWN[name][2] * 60)


def tagline(name):
    return f"{SHOWN[name][4]} ({gmt_of(name)}) \u00b7 {SHOWN[name][5]}"


LAND0 = 1.0     # the cold-open numbers start rolling here and land COUNT later


def cold_open(F, t, cam, a):
    """Before the voice: the continent's longest and shortest day, side by side, as the day spins past."""
    k = a * ease((t - LAND0 + 0.1) / 0.3)
    if k <= 0.01:
        return
    sz = int(round(104 * punch(t, LAND0)))
    F.text((290, 268), counted("11h 24m", (t - LAND0) / COUNT), GLOOCK, sz, PAPER, k, shadow=200)
    F.text((790, 268), counted("17h 20m", (t - LAND0) / COUNT), GLOOCK, sz, GOLD, k, shadow=200)
    F.text((290, 356), "Colombia's northern tip", INTER_SB, 29, STONE, k, shadow=220)
    F.text((790, 356), "Ushuaia", INTER_SB, 29, STONE, k, shadow=220)
    F.text((W // 2, 408), "hours of daylight, the same day", INTER_SB, 29, COPPER_L, a * ease((t - LAND0 - COUNT) / 0.4), shadow=220)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for (lat, lon), col in ((GALLINAS, PAPER), (SHOWN["Ushuaia"][:2], GOLD)):
        x, y, vis = to_xy(lat, lon, cam)
        if vis <= 0:
            continue
        pulse = 0.5 + 0.5 * math.sin((t - LAND0) * 5.0)
        r = 16 + 8 * pulse
        d.ellipse([x - r, y - r, x + r, y + r], outline=col + (int(150 * k),), width=3)
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=col + (int(255 * k),), outline=BG + (int(255 * k),), width=2)
    F.ov.alpha_composite(lay)


def overlay(S, t, utc_min, cam, F, cover=False):
    if cover or t < E_(0) + 1.0:
        a0 = 1.0 if cover else ease((E_(0) - 0.1 - t) / 0.4)
        at_ = 1.0 if cover else ease((E_(0) + 0.9 - t) / 0.5)     # the place tags ride out with the flight
        if not cover and t >= E_(0):
            a0 = 0.0
        F.text((W // 2, 170), "21 December 2026", INTER_SB, 34, GOLD, a0 * (1.0 if cover else ease((t - 0.3) / 0.5)))
        a = a0 if cover else a0 * ease((t - OPEN + 0.15) / 0.4)
        if not cover and t < OPEN:
            cold_open(F, t, cam, ease((OPEN - 0.2 - t) / 0.3))
        F.text((W // 2, 276), "South America's", GLOOCK, 92, PAPER, a, shadow=200)
        F.text((W // 2, 384), "longest day.", GLOOCK, 92, GOLD, a, shadow=200)
        k = a if cover else a * ease((t - OPEN - 1.0) / 0.6)
        parallel(F, cam, MIDNIGHT_SUN, k * at_, GOLD, "No sunset south of here", -60.0)
        a = a if cover else ease((t - OPEN + 0.15) / 0.4) * at_
        k = a if cover else a * ease((t - at("longest", 0.0, 2.4)) / 0.5)
        place(F, cam, SHOWN["Ushuaia"][:2], 170, -40, "Ushuaia", "17h 20m of light", k, True, 28)
        k = a if cover else a * ease((t - at("right", OPEN + 3.0, 2.5) + 0.2) / 0.5)
        place(F, cam, GALLINAS, 230, 60, "Colombia's northern tip", "11h 24m: its shortest day", k, False, 28)
    if cover:
        return
    s, e = S_(1), E_(1)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "Ushuaia, Argentina  \u00b7  54.8\u00b0S", "17h 20m", "sun up 4:51am (07:51 GMT)  \u00b7  sets 10:11pm (01:11 GMT)", sub_size=30, t=t, t0=S_(1) + 1.2)
        q = shown_clock(t, utc_min)
        sr, ss = times(*SHOWN["Ushuaia"][:2], DAY)
        state = "sunset" if abs(utc_min - ss) < 2.5 else ("sun up" if utc_min < ss else "twilight")
        place(F, cam, SHOWN["Ushuaia"][:2], 180, 150, "Ushuaia", f"{fmt12(q - 180)} ({gmt(q)})  \u00b7  {state}",
              a * ease((t - s - 1.6) / 0.5), utc_min < ss + 2.5, 34)
        k = a * ease((t - at("midnight", P[1][0], 11.0)) / 0.5)
        F.panel([70, 1290, 1010, 1376], k, alpha=230)
        F.text((540, 1333), "At midnight (03:00 GMT) the sun is only 12\u00b0 below the horizon", INTER_SB, 28, PAPER, k, shadow=0)
    s, e = S_(2), E_(2)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "S\u00e3o Paulo, Brazil  \u00b7  the noon sun today", "89.9\u00b0 up", "almost straight overhead at 12:04pm (15:04 GMT)", t=t, t0=S_(2) + 1.2)
        parallel(F, cam, TROPIC, a * ease((t - s - 0.8) / 0.5), GOLD, "Tropic of Capricorn", -49.2)
        q = shown_clock(t, utc_min)
        alt_q = float(solar(np.array([SHOWN["São Paulo"][0]]), np.array([SHOWN["São Paulo"][1]]), q)[0])
        alt_s = "89.9" if abs(q - utc(15, 4)) < 2 else f"{alt_q:.0f}"     # the noon figure, as timeanddate gives it
        place(F, cam, SHOWN["São Paulo"][:2], 150, -170, "S\u00e3o Paulo", f"{fmt12(q - 180)} ({gmt(q)})  \u00b7  sun {alt_s}\u00b0 up",
              a * ease((t - s - 1.6) / 0.5), True, 34)
    s, e = S_(3), E_(3)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "Quito, Ecuador  \u00b7  on the equator", "12h 08m", "sun sets 6:16pm (23:16 GMT)  \u00b7  12h 07m to 12h 08m all year", sub_size=30,
             big_size=140, t=t, t0=S_(3) + 1.2)
        parallel(F, cam, 0.0, a * ease((t - s - 0.8) / 0.5), GOLD, "Equator", -75.6)
        q = shown_clock(t, utc_min)
        place(F, cam, SHOWN["Quito"][:2], -160, 160, "Quito", f"{fmt12(q - 300)} ({gmt(q)})  \u00b7  sun up",
              a * ease((t - s - 1.6) / 0.5), True, 34)
    s, e = S_(4), E_(4)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "Caracas, Venezuela  \u00b7  its shortest day", "11h 31m", "sun sets 6:11pm (22:11 GMT)  \u00b7  5h 49m less than Ushuaia", sub_size=30,
             big_size=140, t=t, t0=S_(4) + 1.2)
        q = shown_clock(t, utc_min)
        sr, ss = times(*SHOWN["Caracas"][:2], DAY)
        state = "sunset" if abs(utc_min - ss) < 2.5 else ("sun up" if utc_min < ss else "dusk")
        place(F, cam, SHOWN["Caracas"][:2], 150, 170, "Caracas", f"{fmt12(q - 240)} ({gmt(q)})  \u00b7  {state}",
              a * ease((t - s - 1.6) / 0.5), utc_min < ss + 2.5, 34)
        place(F, cam, GALLINAS, -120, -150, "Colombia's northern tip", "11h 24m", a * ease((t - s - 2.6) / 0.5), False, 28)
    s, e = S_(5), E_(5)
    a = window(t, s + 1.2, e)
    if a > 0:
        sc = shown_clock(t, utc_min, 15)
        head(F, a, "Sunset across South America  \u00b7  Bras\u00edlia time", fmt12(sc - 180), big_size=140)
        F.text((W // 2, 380), f"({gmt(sc)})  \u00b7  local clock times below", INTER_SB, 28, PAPER, a, shadow=230)
        F.text((W // 2, 420), "Chile is on summer time; Brazil and Argentina are not", INTER_SB, 25, STONE, a, shadow=230)
        cross = sweep_crossings()
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        for name in SWEEP:      # a ring of light spreads from each city as its sun goes
            ph = (t - cross.get(name, -99)) / 1.1
            if 0 <= ph < 1:
                x, y, vis = to_xy(*SHOWN[name][:2], cam)
                r1, k = 10 + 74 * (1 - (1 - ph) ** 2.2), a * (1 - ph) ** 1.6 * min(1.0, vis / 0.2)
                d.ellipse([x - r1, y - r1, x + r1, y + r1], outline=GOLD + (int(230 * k),), width=4)
                r2 = 26 * (1 - ph)
                d.ellipse([x - r2, y - r2, x + r2, y + r2], fill=(255, 226, 170, int(120 * k)))
        F.ov.alpha_composite(lay.filter(ImageFilter.GaussianBlur(1.2)))
        for name, (dx, dy) in SWEEP.items():
            ss = sunset_of(name)
            place(F, cam, SHOWN[name][:2], dx, dy, name, tagline(name), a * ease((utc_min - ss + 12) / 10), True, 24)
    s, e = S_(6), E_(6)
    a = window(t, s + 1.2, e)
    if a > 0:
        F.text((W // 2, 168), "Same clock: both on UTC\u22123", INTER_SB, 31, GOLD, a)
        p6 = P[6][0]
        n1, n2 = ease((t - at("natal", p6 - 0.5, 0.2)) / 0.5), ease((t - at("ushuaia", p6, 0.9)) / 0.5)
        k1, k2 = ease((t - at("half", p6, 4.2)) / 0.5), ease((t - at("ushuaias", p6, 5.6)) / 0.5)
        F.text((290, 282), "5:32pm", GLOOCK, 112, PAPER, a * k1)
        F.text((790, 282), "10:11pm", GLOOCK, 112, GOLD, a * k2)
        F.text((290, 378), f"Natal sunset ({gmt_of('Natal')})", INTER_SB, 28, STONE, a * k1)
        F.text((790, 378), f"Ushuaia sunset ({gmt_of('Ushuaia')})", INTER_SB, 28, STONE, a * k2)
        F.text((W // 2, 430), "4h 39m apart, on the same clock", INTER_B, 29, COPPER_L, a * ease((t - at("after", p6 + 3, 6.3)) / 0.5))
        place(F, cam, SHOWN["Natal"][:2], -80, -120, "Natal", f"sunset 5:32pm ({gmt_of('Natal')})" if k1 > 0.5 else "UTC\u22123", a * n1, True, 28)
        place(F, cam, SHOWN["Ushuaia"][:2], 150, -60, "Ushuaia", f"sunset 10:11pm ({gmt_of('Ushuaia')})" if k2 > 0.5 else "UTC\u22123", a * n2, True, 28)
    s, e = S_(7), E_(7)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "Bras\u00edlia, the capital  \u00b7  daylight today", "13h 04m", "sun sets 6:41pm (21:41 GMT)", t=t, t0=S_(7) + 1.2)
        place(F, cam, SHOWN["Brasília"][:2], 60, -130, "Bras\u00edlia", tagline("Brasília"), a * ease((t - s - 0.6) / 0.5), True, 30)
        place(F, cam, SHOWN["São Paulo"][:2], 150, 30, "S\u00e3o Paulo", tagline("São Paulo"), a * ease((t - s - 1.4) / 0.5), False, 26)
        place(F, cam, SHOWN["Rio de Janeiro"][:2], 150, -60, "Rio de Janeiro", tagline("Rio de Janeiro"),
              a * ease((t - s - 1.4) / 0.5), False, 26)
        place(F, cam, SHOWN["Asunción"][:2], -160, -60, "Asunci\u00f3n", tagline("Asunción"), a * ease((t - s - 1.4) / 0.5), False, 26)
        k = a * ease((t - (P[7][0] + 0.62 * (P[7][1] - P[7][0]))) / 0.5)
        place(F, cam, SHOWN["Buenos Aires"][:2], 60, 120, "Buenos Aires", tagline("Buenos Aires"), k, True, 30)
    s, e = S_(8), E_(8)
    a = window(t, s + 1.2, e)
    if a > 0:
        head(F, a, "Solstice today at 5:50pm Bras\u00edlia time (20:50 GMT)", "Then it turns.", big_size=112)
        F.text((W // 2, 390), "hours of daylight, from today to the June solstice", INTER_M, 31, STONE, a)
        turn_chart(F, t, a, s)
    s = S_(9)
    a = window(t, s + 0.6, CLOSE_T + 0.4)
    if a > 0:
        F.text((W // 2, 168), "21 December 2026  \u00b7  South America", INTER_SB, 31, GOLD, a)
        F.text((W // 2, 268), "Hours of daylight", GLOOCK, 100, PAPER, a)
        F.text((W // 2, 376), "today.", GLOOCK, 100, GOLD, a)
        e = S.edges
        labels = ((11, 7.5, -66.0, "11 hours"), (12, (e[12] + e[13]) / 2, -62.0, "12 hours"),
                  (13, (e[13] + e[14]) / 2, -55.0, "13 hours"), (14, (e[14] + e[15]) / 2, -62.0, "14 hours"),
                  (15, (e[15] + e[16]) / 2, -67.0, "15 hours"), (16, (e[16] + e[17]) / 2, -70.0, "16 hours"),
                  (17, -54.4, -67.5, "17 hours"))
        front = -58.0 + 74.0 * ease((t - S_(9) - 0.3) / 3.6)
        for i, (h, lat, lon, txt) in enumerate(reversed(labels)):
            k = a * ease((front - lat - 1.0) / 3.0)
            x, y, vis = to_xy(lat, lon, cam)
            if vis <= 0:
                continue
            ci = BAND_H.index(h) if h in BAND_H else 0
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
    caption(F, t)
    frame.alpha_composite(F.ov)
    return frame


_KEYS = None


def scene_index(t):
    i = 0
    while i + 1 < len(SCENES) and t >= S_(i + 1):
        i += 1
    return i


def sun_in(i, t):
    global _KEYS
    if _KEYS is None:
        _KEYS = sun_keys()
    k = _KEYS[i]
    if t <= k[0][0]:
        return k[0][1]
    for j, (p, q) in enumerate(zip(k, k[1:])):
        if p[0] <= t <= q[0]:
            u = (t - p[0]) / max(1e-6, q[0] - p[0])
            u = u if (i, j) in SUN_LINEAR else ease(u)
            return p[1] + (q[1] - p[1]) * u
    return k[-1][1]


_CROSS = None


def sweep_crossings():
    """Video time at which each city's sunset passes in the sweep (for the light pulse and its chime)."""
    global _CROSS
    if _CROSS is None:
        _CROSS = {}
        ts = np.arange(S_(5), E_(5), 1.0 / FPS / 4)
        us = np.array([sun_in(5, x) for x in ts])
        for name in SWEEP:
            j = int(np.searchsorted(us, sunset_of(name)))
            if 0 < j < len(ts):
                _CROSS[name] = float(ts[j])
    return _CROSS


def scene_state(t, cover=False):
    """Camera, sun and (for a long jump in the clock) the light to dissolve from, at video time t.
    Each scene flies in from the last over MOVE seconds, then drifts."""
    if cover:
        return SCENES[0][0], SCENES[0][2], None
    i = scene_index(t)
    c0, c1, _u0, _u1 = SCENES[i]
    s, e = (0.0 if i == 0 else S_(i)), E_(i)
    if i > 0 and t < s + MOVE:
        k = ease5((t - s) / MOVE)
        pc = SCENES[i - 1][1]
        pu, u0 = sun_in(i - 1, s), sun_in(i, s + MOVE)
        jump = (u0 - pu) % 1440
        if jump <= 90:     # a short step forward: let the sun run
            return lerp(pc, c0, k), pu + jump * k, None
        return lerp(pc, c0, k), u0, (pu, k)     # a long one: dissolve the light instead of racing through a night
    if i == 0 and t < SPIN_END:     # the cold open: a whole day passes as the camera closes in
        k = ease5(t / SPIN_END)
        return lerp((-58.0, -28.0, 470.0), c0, k), SCENES[0][2] - 1440.0 * (1 - k), None
    s0 = SPIN_END if i == 0 else s + MOVE
    u = min(1.0, max(0.0, (t - s0) / max(0.5, e - s0)))
    return lerp(c0, c1, 0.5 * ease(u) + 0.5 * u), sun_in(i, t), None     # keeps moving to the very end


def shown_clock(t, utc_min, step=10):
    """The clock a label shows: exact when the sun is all but still, else in steps sized so the digits change
    no more than about four times a second (no flicker)."""
    rate = abs(scene_state(t + 1.0 / FPS)[1] - utc_min) * FPS      # clock minutes per video second
    if rate < 2.5:
        return round(utc_min)
    st = 5 if rate < 20 else step
    return math.floor(utc_min / st) * st


def map_scene(S, t, cover=False, rt=None):
    cam, utc_min, fade = scene_state(t, cover)
    bands = 0.0 if cover else ease((t - S_(9)) / 0.6)
    sweep = ease((t - S_(9) - 0.3) / 3.6)
    boost = 0.0 if cover else window(t, S_(5) + MOVE * 0.5, E_(6), 1.0)
    if not cover and t < SPIN_END:     # motion blur on the spinning day
        r_ = abs(scene_state(t + 1.0 / FPS)[1] - utc_min)
        rgb = sum(S.base(t, utc_min + r_ * f, cam) for f in (-0.33, 0.0, 0.33)) / 3.0
    else:
        rgb = S.base(t, utc_min, cam, bands=bands, sweep=sweep, boost=boost)
    if fade is not None:
        pu, k = fade
        rgb = S.base(t, pu, cam, bands=bands, sweep=sweep, boost=boost) * (1 - k) + rgb * k
    if not cover:
        dim = window(t, S_(8), E_(8), 0.6)
        rgb *= 1 - 0.35 * dim
    rgb = rgb * (1 - S.scrim) + np.array(BG, np.float32) * S.scrim
    rgb = np.clip(rgb + S.grain, 0, 255).astype(np.uint8)
    frame = Image.fromarray(rgb).convert("RGBA")
    F = Frame()
    overlay(S, t, utc_min, cam, F, cover)
    if not cover:
        caption(F, t)
    chrome(F, S)
    frame.alpha_composite(F.ov)
    return frame


def render_frame(S, t):
    if t < CLOSE_T:
        return map_scene(S, t).convert("RGB")
    if t < CLOSE_T + 0.7:
        return Image.blend(map_scene(S, t), close_scene(S, t), ease5((t - CLOSE_T) / 0.7)).convert("RGB")
    return close_scene(S, t).convert("RGB")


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


# ---- sound -------------------------------------------------------------
CHORDS = [(174.61, 220.00, 261.63, 329.63, 392.00), (196.00, 246.94, 293.66, 392.00),
          (220.00, 261.63, 329.63, 440.00, 523.25), (174.61, 220.00, 261.63, 329.63, 392.00)]
STEP = 9.0     # seconds per chord
BEAT = 60.0 / 96 / 2   # quavers at 96 bpm


def _env(n, att, dec):
    x = np.arange(n) / SR
    return np.clip(x / max(att, 1e-4), 0, 1) * np.exp(-x / dec)


def _put(buf, t0, sig, pan=0.0, gain=1.0):
    j = int(t0 * SR)
    if j >= len(buf) or j + len(sig) <= 0:
        return
    sig = sig[max(0, -j):len(buf) - j] if j < 0 else sig[:len(buf) - j]
    j = max(0, j)
    buf[j:j + len(sig), 0] += sig * gain * math.sqrt(0.5 * (1 - pan))
    buf[j:j + len(sig), 1] += sig * gain * math.sqrt(0.5 * (1 + pan))


def _noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


def _band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], btype="band", fs=SR, output="sos"), x)


def section_gain(t):
    """How much of the pulse and bass is in: from the sunset sweep it builds; 'Then it turns' takes a breath;
    the bands build again into the close."""
    g = np.interp(t, [0, S_(3), S_(5), S_(5) + 2.0, E_(7), S_(8), S_(8) + 1.0, E_(8) - 0.8, S_(9), CLOSE_T, CLOSE_T + 1.2, DURATION],
                  [0, 0.0, 0.15, 0.55, 1.0, 1.0, 0.15, 0.15, 0.6, 1.0, 0.75, 0.6])
    return g


def music(n):
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    # the pad: slow chords, as before, entering after the cold-open hit
    pad = np.zeros((n, 2))
    last = int(DURATION / STEP)
    for i in range(last + 1):
        freqs = CHORDS[i % 4] if i < last else (261.63, 329.63, 392.00, 523.25, 659.25)
        j0, j1 = int(i * STEP * SR), min(n, int((i * STEP + STEP + 1.0) * SR))
        if j1 - j0 < SR:
            continue
        lt = np.arange(j1 - j0) / SR
        env = np.sin(np.pi * np.clip(lt / (STEP + 1.0), 0, 1)) ** 0.85
        for fi, f in enumerate(freqs):
            det = 0.003 * (fi - 2)
            for ch, sign in ((0, -1), (1, 1)):
                pad[j0:j1, ch] += env * 0.25 / len(freqs) * (np.sin(2 * np.pi * f * (1 + sign * det) * lt)
                                                             + 0.16 * np.sin(4 * np.pi * f * (1 + sign * det) * lt))
    pad = sosfilt(butter(4, 920.0, btype="low", fs=SR, output="sos"), pad, axis=0)
    pad *= np.clip((t - LAND0 - COUNT + 0.2) / 1.5, 0, 1)[:, None]
    out += pad / (np.abs(pad).max() + 1e-9)

    g = section_gain(t)
    # a plucked pulse: the chord's notes in quavers, rising
    pl = np.zeros((n, 2))
    k = 0
    tb = S_(3)
    while tb < DURATION - 1.0:
        gi = float(section_gain(np.array([tb]))[0])
        if gi > 0.02:
            ci = int(tb // STEP)
            ch = CHORDS[ci % 4] if ci < int(DURATION / STEP) else (261.63, 329.63, 392.00, 523.25, 659.25)
            notes = sorted(list(ch[:4]) + [f * 2 for f in ch[:3]])
            f = notes[(k * 3) % len(notes)] * 2 if k % 8 not in (3, 7) else notes[k % len(notes)]
            m = int(0.6 * SR)
            x = np.arange(m) / SR
            sig = (np.sin(2 * np.pi * f * x) + 0.25 * np.sin(4 * np.pi * f * x)) * _env(m, 0.004, 0.22)
            _put(pl, tb, sig, pan=0.35 * math.sin(k * 0.9), gain=gi * (1.0 if k % 2 == 0 else 0.7))
        tb += BEAT
        k += 1
    pl = sosfilt(butter(2, 2600.0, btype="low", fs=SR, output="sos"), pl, axis=0)
    out += pl / (np.abs(pl).max() + 1e-9) * 0.55
    # a soft bass under it: the chord's root, an octave down
    bs = np.zeros(n)
    for i in range(int(DURATION / STEP) + 1):
        f = (CHORDS[i % 4] if i < int(DURATION / STEP) else (261.63,))[0] / 2
        j0, j1 = int(i * STEP * SR), min(n, int((i + 1) * STEP * SR) + int(0.3 * SR))
        lt = np.arange(j1 - j0) / SR
        bs[j0:j1] += np.sin(2 * np.pi * f * lt) * np.clip(lt / 0.4, 0, 1) * np.clip((j1 - j0) / SR - lt, 0, 0.3) / 0.3
    out += (bs * g * 0.5)[:, None]
    return out


def effects(n):
    """The cold-open riser and hit, whooshes on the flights, a chime as each city's sun goes, ticks on the sweep
    clock and a soft knock as each big number lands."""
    fx = np.zeros((n, 2))
    hit = LAND0 + COUNT
    # riser: filtered noise opening up as the day spins
    m = int(hit * SR)
    x = np.arange(m) / SR
    nz = _noise(m, 1)
    lo = sosfilt(butter(2, 500, btype="low", fs=SR, output="sos"), nz)
    hi = sosfilt(butter(2, 3000, btype="low", fs=SR, output="sos"), nz)
    w = (x / hit) ** 2
    riser = (lo * (1 - w) + hi * w) * (x / hit) ** 2.2
    _put(fx, 0.0, riser, 0.0, 0.10)
    # the hit: a deep, soft boom with a bright bell on top
    m = int(3.0 * SR)
    x = np.arange(m) / SR
    boom = np.sin(2 * np.pi * (48 * x + 10 * (1 - np.exp(-x / 0.08)))) * _env(m, 0.005, 0.7)
    _put(fx, hit, boom, 0.0, 0.3)
    for f, p in ((523.25, -0.3), (783.99, 0.3), (1046.5, 0.0)):
        bell = (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(2 * np.pi * f * 2.76 * x)) * _env(m, 0.003, 0.9)
        _put(fx, hit, bell, p, 0.06)
    # whooshes on each flight between places
    for i in range(1, 10):
        m = int((MOVE + 0.4) * SR)
        x = np.arange(m) / SR
        u = x / (MOVE + 0.4)
        nz = _noise(m, 10 + i)
        sig = 0.5 * _band(nz, 250, 900) * (1 - u) + 0.5 * _band(nz, 900, 3200) * u
        sig *= np.sin(np.pi * u) ** 2
        L = sig * (1 - u)
        R_ = sig * u
        j = int((S_(i) - 0.1) * SR)
        e = min(n, j + m)
        fx[j:e, 0] += L[:e - j] * 0.05
        fx[j:e, 1] += R_[:e - j] * 0.05
    # chimes as each city's sun goes, rising up the scale as the dark moves south
    cross = sorted(sweep_crossings().items(), key=lambda kv: kv[1])
    scale = [392.00, 440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98]
    m = int(1.8 * SR)
    x = np.arange(m) / SR
    for k, (name, tc) in enumerate(cross):
        f = scale[min(k, len(scale) - 1)]
        bell = (np.sin(2 * np.pi * f * x) + 0.22 * np.sin(2 * np.pi * f * 2.0 * x) + 0.08 * np.sin(2 * np.pi * f * 3.01 * x)) \
            * _env(m, 0.004, 0.55)
        pan = float(np.clip((SHOWN[name][1] + 60) / 25, -0.8, 0.8))
        _put(fx, tc, bell, pan, 0.075 if name != "Ushuaia" else 0.11)
    # ticks: each time the sweep clock moves on
    prev = None
    for fi in range(int((S_(5) + 1.2) * FPS), int(E_(5) * FPS)):
        tt = fi / FPS
        u = scene_state(tt)[1]
        c = shown_clock(tt, u, 15)
        if prev is not None and c != prev:
            m = int(0.03 * SR)
            x = np.arange(m) / SR
            tick = (np.sin(2 * np.pi * 2400 * x) * 0.6 + _band(_noise(m, fi), 2000, 6000) * 0.4) * _env(m, 0.0005, 0.006)
            _put(fx, tt, tick, 0.2, 0.05)
        prev = c
    # a soft knock under each big number as it lands
    m = int(0.5 * SR)
    x = np.arange(m) / SR
    knock = np.sin(2 * np.pi * (70 * x + 6 * (1 - np.exp(-x / 0.03)))) * _env(m, 0.003, 0.12)
    for i in (1, 2, 3, 4, 7):
        _put(fx, S_(i) + 1.2 + COUNT, knock, 0.0, 0.28)
    # into the close: a swell, then a bell chord on 'A year of skies'
    m = int(2.2 * SR)
    x = np.arange(m) / SR
    sw = _band(_noise(m, 99), 400, 2600) * (x / 2.2) ** 2 * np.clip((2.2 - x) / 0.15, 0, 1)
    _put(fx, CLOSE_T - 1.9, sw, 0.0, 0.05)
    m = int(4.0 * SR)
    x = np.arange(m) / SR
    for f, p in ((261.63, -0.3), (392.00, 0.3), (523.25, -0.1), (659.25, 0.2)):
        bell = (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(2 * np.pi * f * 2.0 * x)) * _env(m, 0.004, 1.4)
        _put(fx, CLOSE_T + 0.3, bell, p, 0.05)
    _put(fx, CLOSE_T + 0.3, boom[:int(2.0 * SR)], 0.0, 0.16)
    return fx


def build_audio(out_wav):
    raw = subprocess.run([FF, "-v", "error", "-i", VOICE, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    voice = np.frombuffer(raw, np.float32).astype(np.float64)
    n = int(DURATION * SR)
    voice = np.pad(voice, (int(OPEN * SR), 0))
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]
    speaking = voice[np.abs(voice) > 0.06 * np.abs(voice).max()]
    voice *= 10 ** (-16 / 20) / (np.sqrt(np.mean(speaking ** 2)) + 1e-9)

    t = np.arange(n) / SR
    mus = music(n)
    mus /= np.abs(mus).max() + 1e-9
    mus *= (np.clip(t / 0.3, 0, 1) * np.clip((DURATION - t) / 2.0, 0, 1))[:, None]
    active = (np.abs(voice) > 0.02).astype(np.float32)
    env = gaussian_filter(active[::480].astype(np.float64), 30)
    env = np.interp(np.arange(n), np.arange(len(env)) * 480, np.clip(env * 1.6, 0, 1))
    bed = mus * (0.26 - 0.15 * env)[:, None]
    bed[int(CLOSE_T * SR):] *= 1.3
    fx = effects(n) * (1 - 0.3 * env)[:, None]
    mix = np.tanh((voice[:, None] + bed + fx) * 0.96) / np.tanh(0.96) * 0.9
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
    common = ["-c:v", "libx264", "-preset", "slow", "-b:v", "1350k", "-maxrate", "2400k", "-bufsize", "5200k",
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



def sheet_times():
    return [1.5, P[0][1] - 0.5] + [round((S_(i) + E_(i)) / 2 + 1.0, 1) for i in range(1, 10)] \
        + [round(E_(5) - 0.8, 1), round(E_(8) - 0.8, 1), round(E_(9) - 0.6, 1), round(DURATION - 2.0, 1)]


def words():
    """voice/full_take.wav -> voice/words.json with faster-whisper (small.en), as the sister Reels."""
    from faster_whisper import WhisperModel
    m = WhisperModel("small.en", device="cpu", compute_type="int8")
    raw = subprocess.run([FF, "-v", "error", "-i", VOICE, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout   # decode here: this machine's PyAV is too new for faster-whisper
    segs, _ = m.transcribe(np.frombuffer(raw, np.float32), word_timestamps=True, beam_size=5)
    out = [[round(w.start, 2), round(w.end, 2), w.word.strip()] for s in segs for w in s.words]
    json.dump(out, open(WORDS, "w", encoding="utf-8"))
    print(len(out), "words,", out[-1][1], "s")


def main():
    args = sys.argv[1:]
    if args[:1] == ["--words"]:
        words()
        return
    verify()
    print(f"duration {DURATION:.2f} s, close at {CLOSE_T:.2f} s, paragraphs from {'the take' if os.path.exists(WORDS) else 'guesses'}")
    if args[:1] == ["--chunk"]:
        render_chunk(int(args[1]), int(args[2]), args[3], int(args[4]) if len(args) > 4 else 1)
        return
    if args[:1] == ["--audio"]:
        build_audio(args[1])
        return
    if args[:1] == ["--join"]:
        import glob
        parts = sorted(glob.glob(os.path.join(args[1], "**", "p[0-9][0-9].mp4"), recursive=True), key=os.path.basename)
        assert [os.path.basename(p) for p in parts] == [f"p{i:02d}.mp4" for i in range(len(parts))], parts
        out = args[2] if len(args) > 2 else os.path.join(HERE, "solstice-sunset-sa-ig.mp4")
        encode(out, parts)
        print(f"Saved {out} ({os.path.getsize(out) / 1048576:.2f} MiB)")
        return
    S = World()
    if args[:1] == ["--stills"]:
        out = args[1]
        os.makedirs(out, exist_ok=True)
        ims = []
        for a in (args[2:] or sheet_times()):
            im = render_frame(S, float(a))
            im.save(os.path.join(out, f"t{float(a):05.1f}.jpg"), quality=90)
            ims.append(im)
        check_sheet(ims, os.path.join(out, "sheet.jpg"))
        return
    if args[:1] == ["--cover"]:
        map_scene(S, 0.0, cover=True).convert("RGB").save(os.path.join(HERE, "cover-sa.jpg"), quality=94)
        check_sheet([render_frame(S, t) for t in sheet_times()], os.path.join(HERE, "check-sheet-sa.jpg"))
        return


if __name__ == "__main__":
    main()
