"""'It's already 2027': narrated Reel on a real-terrain 3D globe in the riso inks. Pictures only; sound is mixed by audio.py.
py film.py still 2.0 15 ...   |   py film.py chunk i n out.mp4"""
import os, sys, math, subprocess, datetime as dt
import numpy as np, cv2, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.interpolate import PchipInterpolator
import globe as G
from globe import A, ramp, smooth, sun, HERE, ROOT, GL, IR, IB, WM, INK, CREAM, PINK, SUN
W, H, FPS, SS, CY = 1080, 1920, 30, 1.5, 985
V, DUR = .5, 64.0
D0 = dt.datetime(2026, 12, 31)
# ---- the clock (hours GMT since 00:00 on 31 December) and the camera, both timed to the voice
CLOCK = [(0, 9.95), (7, 10), (13.4, 10.15), (17.4, 11), (18.7, 13), (19.6, 15), (20.7, 18.5), (22.4, 18.7), (25.2, 10.9), (26.4, 11), (28.9, 11.4),
         (31.2, 21.8), (33.9, 22.6), (36.4, 23.6), (39.6, 25.2), (42.0, 35), (43.9, 35.2), (46.0, 23.9), (48.9, 24.1), (52.6, 31.97), (64, 32.15)]
LON = [(0, 60), (2.3, 157), (12.9, 172), (17.4, 160), (19.6, 112), (21.0, 66), (22.6, 64), (25.0, 188.38), (43.8, 188.38), (46.4, 358.2), (64, 359.2)]
LAT = [(0, 8), (2.3, -4), (12.9, -2), (19.6, 8), (22.6, 16), (25.0, -13.8), (43.8, -13.8), (46.4, 53.6), (64, 53.0)]
RAD = [(0, 400), (2.3, 445), (12.9, 470), (22.6, 455), (23.7, 700), (25.6, 17600), (43.6, 19200), (45.1, 480), (45.5, 520), (47.0, 4100), (64, 5200)]
def track(keys, log=False):
    x, y = np.array(keys, float).T; y = np.log(y) if log else y
    p = PchipInterpolator(x, y); return lambda t: float(np.exp(p(t)) if log else p(t))
clock, lon_, lat_, rad_ = track(CLOCK), track(LON), track(LAT), track(RAD, True)

class T_:
    def __init__(s, name):
        z = np.load(os.path.join(HERE, "data", name + ".npz")); s.e = z["e"].astype(np.float32) / 2; lv, x0, y0 = z["o"]; s.n = 256 * 2 ** int(lv); s.x0, s.y0 = x0 * 256, y0 * 256
    def __call__(s, lon, lat):
        y = ((1 - np.arcsinh(np.tan(np.radians(np.clip(lat, -84.9, 84.9)))) / math.pi) / 2 * s.n - s.y0 - .5).astype(np.float32)
        x = ((lon + 180) % 360 / 360 * s.n - s.x0 - .5).astype(np.float32); h, w = s.e.shape
        m = np.clip(np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / 60, 0, 1)
        return cv2.remap(s.e, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), m
_C = {}
def cached(k, f):
    if k not in _C: _C[k] = f()
    return _C[k]
def lights():
    p = os.path.join(HERE, "../solstice-planet/data/black_world.png")
    if not os.path.exists(p): p = os.path.join(HERE, "../solstice-sunset-sa/data/black_world.png")
    L = np.asarray(Image.open(p).convert("RGB"), np.float32).max(-1); L = np.clip((L - 60) / 150, 0, 1)
    return cv2.GaussianBlur(L, (0, 0), 5), L

def globe(t):
    lon0, lat0, R = lon_(t), lat_(t), rad_(t); lon0 = (lon0 + 180) % 360 - 180; tm = D0 + dt.timedelta(hours=clock(t))
    w, h = int(W * SS), int(H * SS); p = math.radians(lat0); r = math.radians; c = float(smooth(math.log2(R / 485), 1.5, 4))
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5 - w / 2) / (R * SS), (CY * SS - np.arange(h, dtype=np.float32) - .5) / (R * SS))
    rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k; Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1))); lon = (lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180
    sla, slo = sun(tm); la = np.radians(lat)
    alt = np.degrees(np.arcsin(np.clip(np.sin(la) * math.sin(r(sla)) + np.cos(la) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(np.float32)
    e, _ = cached("world", lambda: T_("world_z4"))(lon, lat)
    fine = "samoa_z9" if abs(lon0 + 171.6) < 12 and lat0 < 0 else "uk_z6" if abs(lon0) < 25 and lat0 > 30 else None
    if fine and R > 600:
        f, m = cached(fine, lambda: T_(fine))(lon, lat); m = m * float(smooth(R, 600, 1500)); e = e * (1 - m) + f * m
    land = np.where(lat < -84.5, 1, np.clip(e / (25 - 13 * c) + .5, 0, 1)); el = np.maximum(e, 0); q = np.sqrt(el); soft = cv2.GaussianBlur(q, (0, 0), 1.3 * SS)
    gy, gx = np.gradient(soft); sh = np.clip((-gx * .8 - gy * .8) * .42 * SS / 2 * (1 + (.6 if fine == "uk_z6" else 0) * c), -1, 1)
    day = ramp(q, [0, 12, 25, 42, 62, 80], [(246, 126, 138), (250, 146, 134), (253, 172, 134), (255, 200, 150), (255, 228, 196), (255, 246, 236)])
    ngt = ramp(q, [0, 25, 50, 80], [(112, 112, 200), (134, 130, 212), (166, 158, 228), (212, 204, 246)])
    ice = np.clip(smooth(-lat, 63, 67) + smooth(lat, 60, 62) * ((lon > -60) & (lon < -18)), 0, 1)[..., None]
    day = day * (1 - ice) + A(255, 236, 232) * ice; ngt = ngt * (1 - ice) + A(150, 156, 222) * ice
    df = smooth(alt, -7, 5)[..., None]; lnd = np.clip(day * (1 + .42 * sh[..., None]), 0, 255) * df + ngt * (1 + .5 * sh[..., None]) * (1 - df)
    dep = np.clip(-e, 0, 7000); st = [0, 150, 1500, 4000, 6500]
    sd = ramp(dep, st, [(255, 214, 208), (252, 192, 200), (240, 170, 202), (222, 154, 206), (198, 138, 204)]); sn = ramp(dep, st, [(136, 148, 222), (106, 120, 208), (82, 98, 194), (66, 82, 180), (54, 68, 162)])
    # the sea: waves fixed to the ground, crossfading between scales as the camera closes in, and drifting so the light dances
    lv = max(0., math.log2(R / 485)); l0 = int(lv); fr = float(smooth(lv - l0, .2, .8)); hh = 0
    for i, wt in ((l0, 1 - fr), (l0 + 1, fr)):
        if wt < .01: continue
        qk = 1024 / 360 * 9 * 2 ** i; u, v = np.mod(lon * qk, 1024).astype(np.float32), np.mod(-lat * qk, 1024).astype(np.float32)
        f = lambda n, a, b: cv2.remap(n, np.mod(u + a, 1024), np.mod(v + b, 1024), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        hh = hh + wt * (f(G.SWELL, -t * 3, t * 2) * .6 + f(G.MID, 311 + t * 6, 97 - t * 4) * .42 + f(G.FINE, 53 - t * 6, 700 + t * 7) * .16)
    ny_, nx_ = np.gradient(hh); nx_, ny_ = -nx_ * SS * .72, -ny_ * SS * .72; inv = 1 / np.sqrt(nx_ ** 2 + ny_ ** 2 + 1)
    d = np.clip((nx_ * -.24 + ny_ * -.28 + .929) * inv, 0, 1); vis = smooth(Z, .18, .5); twi = np.exp(-((alt + .5) / 6.5) ** 2); D = df[..., 0]
    sea = (sd * df + sn * (1 - df)) * (1 + .09 * (np.clip(-nx_ - ny_, -1, 1) * vis)[..., None])
    sea += ((d ** 60) * vis * (.10 + .22 * D + .5 * twi))[..., None] * A(120, 90, 80) * (1 - .5 * c); sea += ((d ** 420) * vis * (.22 + .7 * D + .9 * twi))[..., None] * A(255, 236, 214) * (1 - .35 * c)
    sx, sy = (np.arange(w) / w - .5)[None], (np.arange(h) / h - .5)[:, None]; path = np.exp(-(((sx - .06) / .16) ** 2 + ((sy - .08) / .2) ** 2))
    sea += ((d ** 130) * path)[..., None] * (A(255, 214, 226) * (1 - df) + A(255, 244, 226) * df) * .55
    sea += (np.exp(-(np.abs(e) / (18 + 42 * c)) ** 1.2) * (.22 + .26 * c) * (.45 + .55 * D))[..., None] * A(90, 80, 70)
    lm = land[..., None]; rgb = sea * (1 - lm) + lnd * lm
    k1 = .62 * np.exp(-((alt - 1.5) / 3.4) ** 2)[..., None]; rgb = rgb * (1 - k1) + A(255, 190, 104) * k1; k2 = .55 * np.exp(-((alt + 5) / 4.2) ** 2)[..., None]; rgb = rgb * (1 - k2) + A(246, 82, 148) * k2
    glow, L = cached("lights", lights); hL, wL = L.shape; lx, ly = ((lon + 180) / 360 * wL - .5).astype(np.float32), ((90 - lat) / 180 * hL - .5).astype(np.float32); nk = smooth(-alt, 1, 9)
    for im, g_, col in ((glow, 1.5, A(255, 120, 120)), (L, 1., A(255, 224, 150))):
        a = np.clip(cv2.remap(im, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * g_ * nk, 0, 1)[..., None] * (1 - ice); rgb = rgb * (1 - a) + col * a
    rgb *= (.80 + .20 * np.sqrt(Z))[..., None]; px = (rho - 1) * R; yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    out = (A(253, 214, 226) * (1 - yy) + A(255, 230, 208) * yy) * np.ones((h, w, 1), np.float32)
    halo = np.exp(-np.clip(px, 0, None) / 34)[..., None]; out = out * (1 - .75 * halo) + A(255, 250, 244) * .75 * halo
    disc = np.clip(.5 - px * SS, 0, 1)[..., None]; out = rgb * disc + out * (1 - disc)
    im = cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    y = np.arange(H, dtype=np.float32); wash = np.clip(smooth(-y, -590, -440) + smooth(y, 1440, 1590) * .85, 0, .94) * smooth(R, 475, 560); wash = wash[:, None, None]
    im = im * (1 - wash) + A(254, 220, 224) * wash; im *= 1 + cached("grain", lambda: np.random.default_rng(5).normal(0, .012, (H, W, 1)).astype(np.float32))
    def xy(lo, la_):
        a, b = r(la_), r(lo - lon0); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b)
        return W / 2 + R * math.cos(a) * math.sin(b), CY - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), xy

# ---- type, cards and fireworks
F = lambda f, s: cached((f, s), lambda: ImageFont.truetype(f, s))
def fade(t, a, b, i=.35, o=.35): return float(smooth(t, a, a + i) * (1 - smooth(t, b - o, b)))
class Lay:
    def __init__(s): s.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def text(s, xy, x, f, z, fill=INK, a="mm"): s.d.text(xy, x, font=F(f, z), fill=fill, anchor=a)
    def pill(s, b, rad=26, fill=CREAM):
        x0, y0, x1, y1 = [int(v) for v in b]; m = Image.new("L", (x1 - x0 + 80, y1 - y0 + 80), 0); ImageDraw.Draw(m).rounded_rectangle((40, 48, 40 + x1 - x0, 48 + y1 - y0), rad, fill=80)
        s.im.alpha_composite(Image.merge("RGBA", [Image.new("L", m.size, c) for c in INK] + [m.filter(ImageFilter.GaussianBlur(12))]), (max(0, x0 - 40), max(0, y0 - 40))); s.d.rounded_rectangle((x0, y0, x1, y1), rad, fill=fill)
    def put(s, im, a):
        if a > .004:
            if a < .999: s.im.putalpha(s.im.getchannel("A").point(lambda v: int(v * a)))
            im.alpha_composite(s.im)
def tag(im, xy, ll, off, a_, b_, al):
    x, y, z = xy(*ll)
    if al <= .004 or z < .12: return
    al *= float(smooth(z, .12, .3)); L = Lay(); w = max(F(IB, 38).getlength(a_), F(IR, 33).getlength(b_)) + 52; cx = min(max(x + off[0], w / 2 + 40), W - w / 2 - 40); cy = y + off[1]
    L.d.line([(x, y), (cx, cy)], fill=CREAM, width=4); L.pill((cx - w / 2, cy - 58, cx + w / 2, cy + 58)); L.text((cx, cy - 22), a_, IB, 38); L.text((cx, cy + 25), b_, IR, 33)
    L.d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=PINK, outline=CREAM, width=5); L.put(im, al)
def burst(im, x, y, t, t0, seed=0, size=1.):
    rng = np.random.default_rng(seed); L = Lay(); any_ = False
    for k in range(7):
        a = t - t0 - k * .26
        if not 0 < a < 1.5: continue
        any_ = True; ox, oy = x + rng.uniform(-95, 95) * size, y - rng.uniform(20, 190) * size; col = [PINK, SUN, CREAM, (255, 150, 120)][k % 4]; n = 26; R_ = 105 * size * (1 - math.exp(-3.4 * a)); al = int(255 * (1 - a / 1.5) ** 1.2)
        for j in range(n):
            th = 2 * math.pi * j / n + k; q = R_ * (1 if j % 2 else .62); px, py = ox + q * math.cos(th), oy + q * math.sin(th) + 42 * size * a * a; s = min(5.5 * size * (1 - a / 2), R_ * .16)
            L.d.line([(ox + .72 * (px - ox), oy + .72 * (py - oy)), (px, py)], fill=col + (al // 2,), width=3); L.d.ellipse((px - s, py - s, px + s, py + s), fill=col + (al,))
    if any_:
        g = L.im.filter(ImageFilter.GaussianBlur(9)); im.alpha_composite(g); im.alpha_composite(L.im)
TITLES = [(0, 13.1, ["It's already", "2027."], 150), (13.3, 22.1, ["Follow midnight", "round the world"], 124), (22.4, 26.2, ["Want to do", "it twice?"], 136),
          (26.4, 36.2, ["Party. Lie in.", "Fly to yesterday."], 118), (36.5, 43.7, ["Then do it", "all again."], 136), (45.0, 49.0, ["London,", "14 hours later"], 124), (49.2, 55.9, ["The first sunrise", "in Britain"], 122)]
CAPS = [(0, "It's ten in the morning on New Year's Eve."), (2.86, "And somewhere, it's already 2027."), (6.82, "On Kiritimati, a coral island in the Pacific,"), (10.08, "it has just struck midnight."),
        (13.04, "From here, the new year heads west,"), (15.4, "through the night."), (16.9, "New Zealand."), (18.2, "Sydney."), (19.05, "Tokyo."), (20.1, "Delhi."), (21.76, "But if one midnight isn't enough for you,"), (24.1, "try Samoa."),
        (25.86, "See in the new year."), (27.6, "Party hard."), (28.75, "Have a lie-in."), (29.88, "Then take a short flight over the date line,"), (32.2, "to American Samoa,"), (33.6, "where it's still last year."),
        (36.02, "You'll be there for a traditional lunch,"), (37.8, "cooked over hot stones."), (39.4, "And ready, in good time, to see it all again."), (43.62, "Back home, London's turn comes"), (45.7, "fourteen hours after that first midnight."),
        (48.66, "And the first sunrise of the year in Britain?"), (52.1, "Just before eight, on the Kent coast."), (55.6, None)]
def ampm(h):
    m = int(round(h * 60)) % 1440; hh = m // 60; return f"{(hh - 1) % 12 + 1}:{m % 60:02d}{'am' if hh < 12 else 'pm'}"
def samoa(im, xy, t):
    a = fade(t, 25.7, 44.0, .5, .4)
    if a <= 0: return
    pa, pb = xy(-171.77, -13.83), xy(-170.70, -14.28); burst(im, pa[0], pa[1], t, 26.45, 3, 1.25); burst(im, pa[0], pa[1], t, 28.0, 9, 1.1); burst(im, pb[0], pb[1], t, 41.6, 5, 1.25); h = clock(t); step = round(h * 6) / 6; L = Lay(); xl = xy(-171.13, -13.8)[0]
    for yy in range(600, 1440, 34): L.d.line([(xl, yy), (xl, yy + 18)], fill=CREAM, width=5)
    L.put(im, fade(t, 29.9, 44.0)); L = Lay()
    for x0, w, nm, off, col in ((54, 440, "Samoa", 13, PINK), (590, 440, "American Samoa", -11, INK)):
        if nm != "Samoa" and t < 29.9: continue
        loc = D0 + dt.timedelta(hours=step + off); L.pill((x0, 556, x0 + w, 790), 30); L.text((x0 + 30, 594), nm, IB, 34, a="lm"); L.text((x0 + 30, 660), ampm(loc.hour + loc.minute / 60), GL, 74, a="lm")
        L.text((x0 + 30, 736), f"{loc:%A} {loc.day} {loc:%B}", IB if True else IR, 32, col if col == INK else (214, 40, 108), a="lm")
    tag(im, xy, (-170.70, -14.28), (-330, 230), "Lunch", "from the umu, the earth oven", fade(t, 37.4, 41.0))
    L.put(im, a); pa, pb = xy(-171.77, -13.83), xy(-170.70, -14.28); L = Lay(); f = float(smooth(t, 31.2, 34.0)); pts = []
    for k in np.linspace(0, 1, 80): pts.append(((1 - k) ** 2 * pa[0] + k * (1 - k) * (pa[0] + pb[0]) + k * k * pb[0], (1 - k) ** 2 * pa[1] + 2 * k * (1 - k) * (pa[1] - 150) + k * k * pb[1]))
    n = int(f * 79)
    for i in range(0, n, 2): L.d.line([pts[i], pts[i + 1]], fill=INK, width=7)
    for p, s in ((pa, "Apia"), (pb, "Pago Pago")): L.pill((p[0] - F(IB, 34).getlength(s) / 2 - 18, p[1] + 30, p[0] + F(IB, 34).getlength(s) / 2 + 18, p[1] + 82), 20); L.text((p[0], p[1] + 56), s, IB, 34); L.d.ellipse((p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9), fill=CREAM)
    x, y = pts[n]; pl = 1 + .35 * math.exp(-((t * 1.2) % 1) * 3); L.d.ellipse((x - 24 * pl, y - 24 * pl, x + 24 * pl, y + 24 * pl), fill=PINK + (90,)); L.d.ellipse((x - 17, y - 17, x + 17, y + 17), fill=PINK, outline=CREAM, width=6)
    L.put(im, a)
def cta(im, t):
    a = float(smooth(t, 55.7, 56.5))
    if a <= 0: return
    bg = cached("cta", ctabg); im.alpha_composite(Image.merge("RGBA", bg.split()[:3] + (Image.new("L", (W, H), int(255 * a)),))); fr = cached("print", printim)
    u = float(1 - (1 - smooth(t, 55.9, 57.3)) ** 2); hh = int(890 * (1 + .025 * (t - 56) / 8)); ww = int(hh * fr.width / fr.height); p = fr.resize((ww, hh), Image.LANCZOS); y = int(980 - hh / 2 + 90 * (1 - u)); L = Lay()
    m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).rectangle((540 - ww // 2 + 8, y + 22, 540 + ww // 2 + 8, y + hh + 26), fill=110); L.im.paste(INK, (0, 0), m.filter(ImageFilter.GaussianBlur(22))); L.im.alpha_composite(p, (540 - ww // 2, y)); L.put(im, u)
    L = Lay(); L.text((540, 296), "Your whole year,", GL, 100); L.text((540, 402), "in light", GL, 100); L.put(im, float(smooth(t, 56.2, 56.8)))
    L = Lay(); L.text((540, 1484), "A Year of Skies: any place, any year from 1940", IB, 36); L.d.rounded_rectangle((290, 1522, 790, 1622), 50, fill=INK); L.text((540, 1571), "warmsector.com", IB, 46, CREAM); L.put(im, float(smooth(t, 58.2, 58.8)))
def ctabg():
    yy = np.linspace(0, 1, H)[:, None, None]; return Image.fromarray(((A(253, 214, 226) * (1 - yy) + A(255, 230, 208) * yy) * np.ones((H, W, 1))).astype(np.uint8)).convert("RGBA")
def printim():
    im = Image.open(os.path.join(ROOT, "marketing/instagram/solstice-print-closeup/print-london-2025-framed.png")).convert("RGBA"); return im.crop(im.getbbox())
def frame(t):
    if t > 56.6: im = cached("cta", ctabg).copy(); xy = None
    else: im, xy = globe(t)
    if xy:
        h = clock(t); lo = (24 - h) * 15; a = fade(t, 13.0, 22.6, .8, .6)
        if a > 0:
            L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
            for p, q in zip(pts, pts[1:]):
                if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 246, 226, 235), width=7)
            g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.6))); L.im = g; L.put(im, a)
        K = (-157.4, 1.9)
        if 1.8 < t < 13.4:
            x, y, z = xy(*K); burst(im, x, y, t, 3.4, 1, .8); burst(im, x, y, t, 10.9, 2, .9)
        tag(im, xy, K, (-150, 330), "Kiritimati, Kiribati", "midnight (10:00 GMT)", fade(t, 6.9, 13.3))
        for nm, ll, off, g_, t0, t1 in (("New Zealand", (174.8, -41.3), (-60, -190), "11:00", 17.3, 19.2), ("Canberra and Sydney", (149.13, -35.28), (-110, 150), "13:00", 18.6, 20.6), ("Tokyo", (139.7, 35.7), (90, -110), "15:00", 19.5, 21.7), ("Delhi", (77.2, 28.6), (60, 210), "18:30", 20.6, 22.9)):
            if t0 < t < t0 + 3.4: x, y, z = xy(*ll); z > .1 and burst(im, x, y, t, t0, int(ll[0]), .6)
            tag(im, xy, ll, off, nm, f"midnight ({g_} GMT)", fade(t, t0, t1, .2, .25))
            if nm[0] == "C":                          # Canberra is always marked; Sydney is the one the voice names
                x, y, z = xy(151.2, -33.9); L = Lay(); L.d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=SUN, outline=CREAM, width=4); L.put(im, fade(t, t0, t1, .2, .25))
        samoa(im, xy, t)
        lx, ly, _ = xy(-.1, 51.5)
        if 46 < t < 51: burst(im, lx, ly, t, 46.9, 11, 1.1)
        tag(im, xy, (-.1, 51.5), (-250, 200), "London", "midnight (00:00 GMT)", fade(t, 46.6, 50.2)); tag(im, xy, (1.38, 51.15), (-250, 230), "Kent coast", "7:58am (GMT)", fade(t, 51.9, 56.2))
    for a_, b_, rows, z in TITLES:
        al = fade(t, a_ - (1 if a_ == 0 else 0), b_, .4, .3)
        if al > 0:
            L = Lay()
            for i, s in enumerate(rows): L.text((W / 2, 296 + i * z * .98), s, GL, z)
            L.put(im, al)
    cta(im, t)
    L = Lay(); L.text((W / 2, 190), "warmsector.com", IB, 30); L.put(im, 1 - float(smooth(t, 55.7, 56.2)))
    for (a_, s), (b_, _) in zip(CAPS, CAPS[1:]):
        if s and (a_ + V - .08 if a_ else 0) <= t < b_ + V - .08:
            w = F(IB, 40).getlength(s); L = Lay(); L.pill((W / 2 - w / 2 - 32, 1528, W / 2 + w / 2 + 32, 1608), 30); L.text((W / 2, 1568), s, IB, 40); L.put(im, float(smooth(t, a_ + V - .1, a_ + V + .06)) if a_ else 1)
    return np.asarray(im.convert("RGB"))
if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "still":
        for s in sys.argv[2:]: Image.fromarray(frame(float(s))).save(os.path.join(HERE, "data", f"t{float(s):05.1f}.jpg"), quality=92)
    else:
        from multiprocessing import Pool
        i, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = 1668; fr = range(N * i // n, N * (i + 1) // n) if i < n else range(N, int(DUR * FPS))   # part n is the print ending, made locally
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "19", "-maxrate", "6M", "-bufsize", "12M", "-preset", "slow", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        with Pool(4) as pool:
            for f in pool.imap(frame, [k / FPS for k in fr]): p.stdin.write(f.tobytes())
        p.stdin.close(); sys.exit(p.wait())
