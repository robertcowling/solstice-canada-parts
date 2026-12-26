"""Style frames for 'It's already 2027': a real-terrain globe in the riso inks (pink, apricot, blue). Stills only.
py globe.py g1 g2 g3 g4"""
import os, sys, math, datetime as dt
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
W, H, SS = 1080, 1920, 2
GL = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf"); FS = os.path.join(ROOT, "studio/jobs/history/fonts/static")
IR, IB = os.path.join(FS, "Inter-Regular.ttf"), os.path.join(FS, "Inter-Bold.ttf")
WM = os.path.join(ROOT, "marketing/instagram/ads/white-christmas/warm-sector-tight-white-800.png")
A = lambda *c: np.array(c, np.float32)
INK = (34, 52, 132); CREAM = (255, 244, 234); PINK = (255, 92, 150); SUN = (255, 196, 92)

def ramp(v, stops, cols):
    c = np.array(cols, np.float32); return np.stack([np.interp(v, stops, c[:, i]) for i in range(3)], -1).astype(np.float32)
def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def sun(t):
    """Sub-solar latitude and longitude (degrees) at a UTC datetime; good to a few hundredths of a degree."""
    n = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    L = math.radians((280.460 + .9856474 * n) % 360); g = math.radians((357.528 + .9856003 * n) % 360)
    lam = L + math.radians(1.915 * math.sin(g) + .020 * math.sin(2 * g)); e = math.radians(23.4393 - 4e-7 * n)
    ra = math.atan2(math.cos(e) * math.sin(lam), math.cos(lam)); dec = math.asin(math.sin(e) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24 * 15
    return math.degrees(dec), (math.degrees(ra) - gmst + 540) % 360 - 180

class Tex:
    def __init__(s, name, z, x0, y0):
        s.e = np.load(os.path.join(HERE, "data", name + ".npy")); s.n = 256 * 2 ** z; s.x0, s.y0 = x0 * 256, y0 * 256
    def __call__(s, arr, lon, lat):
        la = np.radians(np.clip(lat, -84.9, 84.9))
        x = ((lon + 180) % 360 / 360 * s.n - s.x0 - .5).astype(np.float32)
        y = ((1 - np.arcsinh(np.tan(la)) / math.pi) / 2 * s.n - s.y0 - .5).astype(np.float32)
        return cv2.remap(arr, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
def noise(sy, sx, seed):
    n = np.random.default_rng(seed).standard_normal((1024, 1024)).astype(np.float32)
    a = gaussian_filter(n, (sy, sx), mode="wrap") - gaussian_filter(n, (sy * 4, sx * 4), mode="wrap"); return (a / a.std()).astype(np.float32)
SWELL, MID, FINE = noise(16, 6, 1), noise(5, 2, 2), noise(2, .9, 3)

def globe(cam, t, tex, cy=1040, relief=1.0, close=False):
    lon0, lat0, R = cam; w, h = W * SS, H * SS
    X, Y = np.meshgrid((np.arange(w, dtype=np.float32) + .5 - w / 2) / (R * SS), (cy * SS - np.arange(h, dtype=np.float32) - .5) / (R * SS))
    rho = np.hypot(X, Y); k = np.where(rho > .9995, .9995 / np.maximum(rho, 1e-9), 1); X, Y = X * k, Y * k
    Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1)); p = math.radians(lat0)
    lat = np.degrees(np.arcsin(np.clip(Z * math.sin(p) + Y * math.cos(p), -1, 1)))
    lon = (lon0 + np.degrees(np.arctan2(X, Z * math.cos(p) - Y * math.sin(p))) + 180) % 360 - 180
    sla, slo = sun(t); r = math.radians
    alt = np.degrees(np.arcsin(np.clip(np.sin(np.radians(lat)) * math.sin(r(sla)) + np.cos(np.radians(lat)) * math.cos(r(sla)) * np.cos(np.radians(lon - slo)), -1, 1))).astype(np.float32)
    e = tex(tex.e, lon, lat)
    land = np.clip(e / (12 if close else 25) + .5, 0, 1)
    land = np.where(lat < -84.5, 1, land); el = np.maximum(e, 0); soft = cv2.GaussianBlur(np.sqrt(el), (0, 0), 1.2 * SS)
    gy, gx = np.gradient(soft); sh = np.clip((-gx * .8 - gy * .8) * (.34 if not close else .42) * relief * SS / 2, -1, 1)   # lit from the upper left
    # land: rose lowlands to apricot uplands to cream peaks; night side in deep blue with lifted ridges
    day = ramp(np.sqrt(el), [0, 12, 25, 42, 62, 80], [(246, 126, 138), (250, 146, 134), (253, 172, 134), (255, 200, 150), (255, 228, 196), (255, 246, 236)])
    ngt = ramp(np.sqrt(el), [0, 25, 50, 80], [(112, 112, 200), (134, 130, 212), (166, 158, 228), (212, 204, 246)])
    ice = np.clip(smooth(-lat, 63, 67) + smooth(lat, 60, 62) * ((lon > -60) & (lon < -18)), 0, 1)[..., None]
    day = day * (1 - ice) + A(255, 236, 232) * ice; ngt = ngt * (1 - ice) + A(150, 156, 222) * ice
    day = np.clip(day * (1 + .42 * sh[..., None]), 0, 255); ngt = ngt * (1 + .5 * sh[..., None])
    df = smooth(alt, -7, 5)[..., None]
    lnd = day * df + ngt * (1 - df)
    # sea: real depth, then a moving swell that catches the light
    dep = np.clip(-e, 0, 7000)
    sd = ramp(dep, [0, 150, 1500, 4000, 6500], [(255, 214, 208), (252, 192, 200), (240, 170, 202), (222, 154, 206), (198, 138, 204)])
    sn = ramp(dep, [0, 150, 1500, 4000, 6500], [(136, 148, 222), (106, 120, 208), (82, 98, 194), (66, 82, 180), (54, 68, 162)])
    q = (26.0 if not close else 620.0) * (1 if close else min(1, R / 900 + .45))
    u = (((lon - lon0 + 540) % 360 - 180) * np.cos(np.radians(lat)) * q).astype(np.float32); v = (-lat * q % 1024).astype(np.float32)
    f = lambda n, a, b: cv2.remap(n, u + a, v + b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    hh = f(SWELL, 0, 0) * .6 + f(MID, 311, 97) * .42 + f(FINE, 53, 700) * .16
    ny_, nx_ = np.gradient(hh); s = 1.5 if not close else .62
    nx_, ny_ = -nx_ * s, -ny_ * s; inv = 1 / np.sqrt(nx_ ** 2 + ny_ ** 2 + 1)
    d = np.clip((nx_ * -.24 + ny_ * -.28 + .929) * inv, 0, 1); face = np.clip(-nx_ - ny_, -1, 1)
    vis = smooth(Z, .18, .5) if not close else np.ones_like(Z)
    twi = np.exp(-((alt + .5) / 6.5) ** 2)
    sea = sd * df + sn * (1 - df)
    sea = sea * (1 + (.10 if not close else .05) * (face * vis)[..., None])
    sea += ((d ** 60) * vis * (.10 + .22 * df[..., 0] + .5 * twi))[..., None] * A(120, 90, 80)
    sea += ((d ** 420) * vis * (.22 + .7 * df[..., 0] + .9 * twi))[..., None] * A(255, 236, 214)
    path = np.exp(-(((X - .10) / .20) ** 2 + ((Y + .18) / .62) ** 2)) if not close else np.exp(-((X * R / 300 - .4) ** 2 + (Y * R / 420 + .5) ** 2))
    glit = (d ** (150 if not close else 90)) * path
    sea += glit[..., None] * (A(255, 214, 226) * (1 - df) + A(255, 244, 226) * df) * (.62 if not close else .75)
    lm = land[..., None]
    coast = np.exp(-(np.abs(e) / (18 if close else 60)) ** 1.2) * (1 - land)
    sea += (coast * (.5 if close else .22))[..., None] * A(90, 80, 70)
    rgb = sea * (1 - lm) + lnd * lm
    # the edge of night: a band of apricot light, then fluorescent pink
    if not close:
        rgb = rgb * (1 - .62 * np.exp(-((alt - 1.5) / 3.4) ** 2)[..., None]) + A(255, 190, 104) * .62 * np.exp(-((alt - 1.5) / 3.4) ** 2)[..., None]
        k2 = .55 * np.exp(-((alt + 5) / 4.2) ** 2)[..., None]; rgb = rgb * (1 - k2) + A(246, 82, 148) * k2
    if not close:                                    # city lights
        L = np.asarray(Image.open(os.path.join(HERE, "../solstice-planet/data/black_world.png")).convert("RGB"), np.float32)
        L = np.clip((L.max(-1) - 60) / 150, 0, 1); hL, wL = L.shape
        lx, ly = ((lon + 180) / 360 * wL - .5).astype(np.float32), ((90 - lat) / 180 * hL - .5).astype(np.float32)
        nk = smooth(-alt, 1, 9)
        for im, g_, c in ((cv2.GaussianBlur(L, (0, 0), 5), 1.5, A(255, 120, 120)), (L, 1.0, A(255, 224, 150))):
            a = np.clip(cv2.remap(im, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * g_ * nk, 0, 1)[..., None] * (1 - ice); rgb = rgb * (1 - a) + c * a
        rgb *= (.80 + .20 * np.sqrt(Z))[..., None]
    px = (rho - 1) * R
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    paper = A(253, 214, 226) * (1 - yy) + A(255, 230, 208) * yy
    out = paper * np.ones((h, w, 1), np.float32)
    halo = np.exp(-np.clip(px, 0, None) / 34)[..., None]; out = out * (1 - .75 * halo) + A(255, 250, 244) * .75 * halo
    disc = np.clip(.5 - px * SS, 0, 1)[..., None]
    out = rgb * disc + out * (1 - disc)
    im = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)
    im *= 1 + np.random.default_rng(5).normal(0, .013, (H, W, 1)).astype(np.float32)
    def xy(lo, la):
        a, b = r(la), r(lo - lon0)
        c = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b)
        return W / 2 + R * math.cos(a) * math.sin(b), cy - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), c
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), xy

def T(d, xy, s, f, sz, fill=INK, a="mm"): d.text(xy, s, font=ImageFont.truetype(f, sz), fill=fill, anchor=a)
def pill(im, box, rad=26, fill=CREAM):
    sh = Image.new("L", im.size, 0); x0, y0, x1, y1 = box
    ImageDraw.Draw(sh).rounded_rectangle((x0, y0 + 8, x1, y1 + 8), rad, fill=70); sh = sh.filter(ImageFilter.GaussianBlur(14))
    im.paste(INK, (0, 0), sh); ImageDraw.Draw(im).rounded_rectangle(box, rad, fill=fill)
def tag(im, p, q, a, b, anchor="l"):
    d = ImageDraw.Draw(im); w = max(d.textlength(a, ImageFont.truetype(IB, 36)), d.textlength(b, ImageFont.truetype(IR, 31))) + 48
    x = q[0] if anchor == "l" else q[0] - w; d.line([p, (x + w / 2, q[1])], fill=CREAM, width=4)
    pill(im, (x, q[1] - 56, x + w, q[1] + 56)); d = ImageDraw.Draw(im)
    T(d, (x + 24, q[1] - 21), a, IB, 36, a="lm"); T(d, (x + 24, q[1] + 24), b, IR, 31, a="lm")
    d.ellipse((p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14), fill=PINK, outline=CREAM, width=5)
def furn(im, rows, size, cap):
    d = ImageDraw.Draw(im); T(d, (W / 2, 120), "warmsector.com", IB, 28)
    for i, s in enumerate(rows): T(d, (W / 2, 235 + i * size * 1.05), s, GL, size)
    ls, cur = [], ""
    for w in cap.split():
        n = (cur + " " + w).strip()
        if d.textlength(n, ImageFont.truetype(IB, 42)) > 860: ls.append(cur); cur = w
        else: cur = n
    ls.append(cur); y = 1640; wd = max(d.textlength(s, ImageFont.truetype(IB, 42)) for s in ls)
    pill(im, (W / 2 - wd / 2 - 34, y - 42, W / 2 + wd / 2 + 34, y + 42 + 54 * (len(ls) - 1)), 30); d = ImageDraw.Draw(im)
    for i, s in enumerate(ls): T(d, (W / 2, y + i * 54), s, IB, 42)
    m = Image.open(WM).convert("RGBA").split()[3]; m = m.resize((230, round(m.height * 230 / m.width)), Image.LANCZOS); im.paste(INK, (W // 2 - 115, 1800), m)
def midnight(im, xy, off):
    """The new year's leading edge: where clocks at this whole-hour offset strike twelve (drawn on its meridian)."""
    g = Image.new("L", im.size, 0); d = ImageDraw.Draw(g); pts = [xy(off, la) for la in np.arange(-89, 89.1, 1)]
    for a, b in zip(pts, pts[1:]):
        if a[2] > 0 and b[2] > 0: d.line([a[:2], b[:2]], fill=255, width=6)
    im.paste((255, 120, 170), (0, 0), g.filter(ImageFilter.GaussianBlur(16)).point(lambda v: min(255, int(v * 2.6)))); im.paste((255, 250, 232), (0, 0), g)
WORLD = lambda: Tex("world_z4", 4, 0, 0)

def g1():
    im, xy = globe((158, -4, 485), dt.datetime(2026, 12, 31, 10, 0), WORLD()); p = xy(-157.4, 1.9)
    furn(im, ["It's already", "2027."], 150, "It's ten in the morning on New Year's Eve.")
    g = Image.new("L", im.size, 0); ImageDraw.Draw(g).ellipse((p[0] - 60, p[1] - 60, p[0] + 60, p[1] + 60), fill=230); im.paste(SUN, (0, 0), g.filter(ImageFilter.GaussianBlur(24)))
    tag(im, p[:2], (560, 1330), "Kiritimati, Kiribati", "midnight (10:00 GMT)"); return im
def g2():
    im, xy = globe((52, 16, 485), dt.datetime(2026, 12, 31, 18, 30), WORLD()); midnight(im, xy, 82.5)
    furn(im, ["Follow midnight", "round the world"], 122, "Delhi's turn. In London, it's half past six.")
    tag(im, xy(77.2, 28.6)[:2], (690, 1130), "Delhi", "midnight (18:30 GMT)", "r"); tag(im, xy(-.1, 51.5)[:2], (110, 1350), "London", "6:30pm (GMT)"); return im
def samoa(t, title, cap, a, b):
    tex = Tex("samoa_z9", 9, 7, 272); im, xy = globe((-171.62, -13.80, 19200), t, tex, cy=1010, close=True)
    top = Image.new("L", im.size, 0); q = np.zeros((H, W)); y = np.arange(H)[:, None]
    q[:] = np.maximum(smooth(-y, -620, -400), smooth(y, 1520, 1680) * .9) * 255
    im.paste((254, 220, 224), (0, 0), Image.fromarray(q.astype(np.uint8))); furn(im, title, 116, cap); d = ImageDraw.Draw(im)
    xl = xy(-171.13, -13.8)[0]
    for yy in range(560, 1540, 34): d.line([(xl, yy), (xl, yy + 18)], fill=CREAM, width=5)
    pa, pb = xy(-171.77, -13.83), xy(-170.70, -14.28); n = 60
    arc = [((1 - k) ** 2 * pa[0] + 2 * k * (1 - k) * (pa[0] + pb[0]) / 2 + k * k * pb[0], (1 - k) ** 2 * pa[1] + 2 * k * (1 - k) * (pa[1] - 150) + k * k * pb[1]) for k in np.linspace(0, 1, n)]
    for i in range(0, n - 1, 2): d.line([arc[i], arc[i + 1]], fill=INK, width=6)
    for p, x, y_, r_ in ((pa, 60, 640, a), (pb, xl + 28, 640, b)):
        w = 330 if x > 500 else 420; pill(im, (x, y_ - 62, x + w, y_ + 118)); d = ImageDraw.Draw(im)
        T(d, (x + 24, y_ - 28), r_[0], IB, 31, a="lm"); T(d, (x + 24, y_ + 28), r_[1], GL, 56, a="lm"); T(d, (x + 24, y_ + 86), r_[2], IR, 28, a="lm")
        d.ellipse((p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14), fill=PINK, outline=CREAM, width=5)
    return im, xy, pa, pb
def g3():
    im, xy, pa, pb = samoa(dt.datetime(2026, 12, 31, 22, 0), ["Party. Lie in.", "Do it all again."], "Fly over the date line, and it's still last year.",
                           ("Samoa", "Friday", "1 January 2027"), ("American Samoa", "Thursday", "31 December 2026"))
    d = ImageDraw.Draw(im)
    for p, s in ((pa, "Apia"), (pb, "Pago Pago")): T(d, (p[0], p[1] + 44), s, IB, 34)
    return im
def g4():
    im = Image.open(os.path.join(HERE, "frames", "g3.jpg")).filter(ImageFilter.GaussianBlur(22)); im = Image.blend(im, Image.new("RGB", im.size, (254, 222, 220)), .72)
    furn(im, ["Two midnights,", "one weekend bag"], 116, "Ready in good time to see it all again.")
    d = ImageDraw.Draw(im); y0 = 530; st = 194; rows = [("12am", "Midnight in Samoa", "Happy New Year. Party hard.", 0, 1), ("10am", "A lie-in", "You've earned it.", 0, 0),
        ("11am", "Fly over the date line", "It's Thursday again.", 1, 0), ("1pm", "Lunch from the umu", "The traditional earth oven.", 1, 0), ("12am", "Midnight in American Samoa", "Happy New Year. Again.", 1, 1)]
    d.line([(262, y0 + 40), (262, y0 + 40 + 2 * st)], fill=PINK, width=8); d.line([(262, y0 + 40 + 2 * st), (262, y0 + 40 + 4 * st)], fill=INK, width=8)
    for i, (h, a, b, amer, big) in enumerate(rows):
        y = y0 + 40 + i * st; pill(im, (310, y - 74, 1020, y + 74), 26); d = ImageDraw.Draw(im); r = 26 if big else 17
        T(d, (222, y), h, GL, 52, a="rm"); d.ellipse((262 - r, y - r, 262 + r, y + r), fill=INK if amer else PINK, outline=CREAM, width=6)
        T(d, (344, y - 24), a, IB, 40, a="lm"); T(d, (344, y + 30), b, IR, 34, a="lm")
    return im
if __name__ == "__main__":
    for n in sys.argv[1:]: globals()[n]().save(os.path.join(HERE, "frames", n + ".jpg"), quality=94); print(n)
