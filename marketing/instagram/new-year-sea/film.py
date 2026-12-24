"""South East Asia gets New Year in the wrong order. py film.py still OUT t t | chunk i n out.mp4 | plan. Timed by voice/marks.json."""
import math, os, subprocess, sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import globe_sea as E, script, strait as ST
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(HERE + "/../../.."); sys.path.append(os.path.abspath(HERE + "/../new-year-light")); import fire
W, H, FPS = 1080, 1920, 30; PAPER, STONE, GOLD, BAND = E.PAPER, E.STONE, E.GOLD, E.BAND; cached = E.cached
fire.PAL = [(fire.CREAM, fire.GOLD), (fire.GOLD, fire.AMBER), (fire.CREAM, fire.AMBER), (fire.GOLD, fire.CREAM)]; fire.KIND = ["peony", "chrys", "peony", "willow", "chrys", "peony", "chrys"]
GL, IR, IB = ROOT + "/brand/fonts/Gloock-Regular.ttf", ROOT + "/studio/jobs/history/fonts/static/Inter-Regular.ttf", ROOT + "/studio/jobs/history/fonts/static/Inter-Bold.ttf"; F = lambda f, s: cached((f, s), lambda: ImageFont.truetype(f, s))
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d; DUR = K["dur"]; END = a("print") - .45
def ss(t, p, q): u = min(max((t - p) / max(q - p, 1e-6), 0), 1); return u * u * (3 - 2 * u)
def fade(t, p, q, i=.35, o=.35): return ss(t, p, p + i) * (1 - ss(t, q - o, q))
# the film time each midnight arrives
T = [0, a("first", 0, .45), a("two", 0, .35), a("next", 0, .1), a("last", 0, .75)]; DRAIN = z("hook", d=.95); SWEEP = 2.35; JUMP = a("old", 3, .1); IN, OUT = a("bat") - .45, z("old", d=.25); N = 4
_clock = PchipInterpolator(*np.array([(0, 17.5), (DRAIN, 17.5), (DRAIN + .05, 14.2), (T[1], 15), (z("first", d=-.2), 15.02), (T[2], 16), (OUT, 16.02), (T[3], 17), (z("three"), 17.02), (T[4], 17.5), (DUR + 1, 17.51)]).T)
def clock(t): return 17.5 if t < DRAIN else float(_clock(t))
def sunclock(t):                                                                                            # the opening: a day and a sunset sweep over the still globe, then the four colours light
    if t < SWEEP: u = t / SWEEP; return -2.4 + 19.9 * (.55 * u + .45 * u * u * (3 - 2 * u))
    return 17.5 - 2.5 * ss(t, DRAIN - .2, DRAIN + 1.6) if t < T[1] else max(clock(t), 15.)
SPREAD = [0, 7.5, 7.5, 6.5, 4.5]                                                                            # degrees a second, out from the cities
def on(t):
    def f(k, d):
        q = t - T[k] - d / SPREAD[k]; o = np.clip(q / .55, 0, 1); o = o * o * (3 - 2 * o); e = np.where(q > 0, np.exp(-np.clip(q, 0, None) / .45), 0) * np.clip(q / .12, 0, 1) * .7
        if t < DRAIN + 1.4:                                                                                 # the opening: after nightfall the four light in the order they come, then go dark
            back = DRAIN + (N - k) * .12; r0 = SWEEP - .1 + (k - 1) * .28; o = np.maximum(o, ss(t, r0, r0 + .3) * (1 - ss(t, back, back + .5))); p = t - r0; e = e + .8 * math.exp(-max(p, 0) / .45) * min(max(p, 0) / .12, 1) * (1 - ss(t, back, back + .5))
        if t > a("ask"): p = t - a("ask") - (k - 1) * .32; e = e + .5 * math.exp(-max(p, 0) / .5) * min(max(p, 0) / .12, 1)
        return o.astype(np.float32), e.astype(np.float32)
    return f
_g = np.arange(-4, DUR + 4, 1 / 30)
def glide(keys, s, log=False):
    x, y = np.array([(-4, keys[0][1])] + sorted(keys) + [(DUR + 4, keys[-1][1])], float).T; y = np.log(y) if log else y; w = gaussian_filter1d(PchipInterpolator(x, y)(_g), s * 30, mode="nearest"); return lambda t: float(np.exp(np.interp(t, _g, w)) if log else np.interp(t, _g, w))
#        time                   lon    lat     R    centre y
CAM = [(0, 116.5, 5.5, 960, 1075), (DRAIN - .1, 116.5, 5.5, 960, 1075), (a("first", 0, .9), 131.5, -4.5, 1880, 1040), (z("first"), 132.5, -4.5, 1960, 1040), (a("two", 0, .9), 118.5, 8.8, 1780, 1040), (a("two", 1, -.2), 117.5, 8.6, 1780, 1040), (a("two", 1, 1.3), 111.5, 6.8, 1880, 1040), (z("two"), 111.0, 6.6, 1920, 1040),
       (a("jak", 0, 1.1), 105.9, -2.4, 3900, 1040), (IN + .7, 105.9, -2.5, 4150, 1040), (IN + 1.8, 104.5, 7.4, 1500, 1010), (OUT - .8, 104.5, 7.4, 1500, 1010), (a("three", 0, -.1), 104.0, 7.4, 1570, 1010), (a("three", 0, 1.1), 118.4, -1.6, 1180, 1070), (z("three"), 118.4, -1.8, 1205, 1070),
       (a("last", 0, 1.1), 98.5, 18.6, 1900, 1040), (z("last"), 98.0, 18.8, 2020, 1040), (a("ask", 0, 1.1), 117.5, 5.5, 960, 1090), (DUR, 116.5, 5.5, 990, 1090)]
lon_, lat_, rad_, cy_ = (glide([(k[0], k[i]) for k in CAM], .5, i == 3) for i in (1, 2, 3, 4))
class Lay:
    def __init__(s): s.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def text(s, xy, x, f, size, fill=PAPER, an="mm"): s.d.text(xy, x, font=F(f, size), fill=fill, anchor=an)
    def put(s, im, al, blur=11, k=2.1):
        if al < .004: return
        m = s.im.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda q: int(min(235, q * k) * al)); sh = Image.new("RGBA", (W, H), (9, 6, 18, 0)); sh.putalpha(m); im.alpha_composite(sh)
        if al < .999: s.im.putalpha(s.im.getchannel("A").point(lambda q: int(q * al)))
        im.alpha_composite(s.im)
light = lambda c, k=.35: tuple(int(v + (255 - v) * k) for v in c)
G_ = lambda k: f"midnight ({('15:00', '16:00', '17:00', '17:30')[k - 1]} GMT)"
#          name                    lat     lon     from             to                 side: r l a b, lift, second line, colour, on the strait
LAB = [("Dili, Timor-Leste", -8.56, 125.57, T[1] + .1, z("first", d=.75), "b", 0, G_(1), 1, 0), ("Jayapura, Indonesia", -2.55, 140.7, T[1] + .9, z("first", d=.75), "a", 0, "midnight", 1, 0),
       ("Manila", 14.6, 121.0, T[2] + .15, a("two", 1, 1.4), "r", 0, G_(2), 2, 0), ("Singapore", 1.35, 103.82, a("two", 1, .1), z("two", d=.4), "b", 0, G_(2), 2, 0),
       ("Singapore", 1.35, 103.82, a("jak", 0, .7), IN + .3, "a", 0, G_(2), 2, 0), ("Jakarta", -6.2, 106.85, a("jak", 0, .7), IN + .3, "b", 0, "still 11pm (16:00 GMT)", 3, 0),
       ("Singapore", 1.145, 103.70, a("bat", 0, .1), a("old", 0, 2.4), "b", -78, G_(2), 2, 1), ("Batam, Indonesia", .93, 104.03, a("bat", 0, .4), a("old", 0, 2.4), "b", -78, "still 11pm", 3, 1),
       ("Hanoi", 21.03, 105.85, T[3] + .35, a("three", 0, .15), "r", 0, "midnight", 3, 0), ("Bangkok", 13.75, 100.5, T[3] + .2, a("three", 0, .15), "l", 0, "midnight", 3, 0), ("Jakarta", -6.2, 106.85, T[3] + .1, a("three", 0, .15), "b", 0, G_(3), 3, 0),
       ("Yangon, Myanmar", 16.84, 96.17, T[4] + .15, z("last", d=.5), "b", 0, G_(4), 4, 0)]
def labels(im, xy, t, st=0):
    for n, la, lo, p, q, side, lift, sub, k, s_ in LAB:
        al = fade(t, p, q, .3, .35)
        if al < .01 or s_ != st: continue
        x, y, d = xy(lo, la)
        if d < .1: continue
        L = Lay(); c = light(BAND[k], .58); f1, f2 = F(IB, 42), F(IB, 31); w = max(f1.getlength(n), f2.getlength(sub)); cx, cy = {"r": (x + 34 + w / 2, y + lift), "l": (x - 34 - w / 2, y + lift), "a": (x, y - 78 - lift), "b": (x, y + 78 + lift)}[side]; cx = min(max(cx, 46 + w / 2), W - (130 if cy > 900 else 46) - w / 2)
        s = t - p
        if not st: rr = 11 + 46 * (1 - math.exp(-s / .8)); L.d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=c + (int(220 * math.exp(-s / .9)),), width=3); L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=c, outline=PAPER, width=3)
        L.text((cx, cy - 19), n, IB, 42); L.text((cx, cy + 23), sub, IB, 31, c); L.put(im, al)
def line(im, P, al, u=1., col=PAPER, w=4):                                                                  # a fine glowing line through points, drawn on
    if al < .01 or u <= 0: return
    P = np.array(P, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, s[-1] * u, 90); P = np.stack([np.interp(q, s, P[:, i]) for i in (0, 1)], 1); c = np.zeros((H, W), np.uint8); cv2.polylines(c, [np.round(P * 16).astype(np.int32)], False, 255, w, cv2.LINE_AA, 4)
    g = np.clip(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 7) * 1.3, 0, 170)
    for m, k in ((g, (9, 6, 18)), (c, col)): o = Image.new("RGBA", (W, H), k + (0,)); o.putalpha(Image.fromarray((m * al).astype(np.uint8))); im.alpha_composite(o)
def east(im, xy, t):                                                                                        # Jakarta really is further east: a line north to south through each city, and the gap between them
    al = fade(t, a("jak", 0, .9), IN + .25, .3, .35)
    if al <= 0: return
    u = ss(t, a("jak", 0, .9), a("jak", 0, 1.8)); A, B = xy(103.82, -2.6)[:2], xy(106.85, -2.6)[:2]
    for lo, la0, la1, k in ((103.82, .95, -4.2, 2), (106.85, -5.75, -1.0, 3)): line(im, [xy(lo, la)[:2] for la in np.linspace(la0, la1, 24)], al * .85, u, light(BAND[k], .5), 3)
    v = ss(t, a("jak", 0, 1.4), a("jak", 0, 2.2)); x = A[0] + (B[0] - A[0]) * v
    if v > 0: line(im, [A, (x, B[1])], al, 1., PAPER, 5); line(im, [(x - 20, B[1] - 18), (x - 2, B[1]), (x - 20, B[1] + 18)], al, 1., PAPER, 5); L = Lay(); L.text((B[0] + 30, B[1] - 22), "335 km", IB, 42, an="lm"); L.text((B[0] + 30, B[1] + 20), "further east", IB, 31, STONE, an="lm"); L.put(im, al * v)
def gap(im, xy, t):                                                                                         # the narrowest water between the two islands
    al = fade(t, a("bat", 1, .2), a("old", 0, 2.4), .3, .35)
    if al > 0: P, Q = xy(*NEAR[0][::-1])[:2], xy(*NEAR[1][::-1])[:2]; line(im, [P, Q], al, ss(t, a("bat", 1, .2), a("bat", 1, .9)), PAPER, 4); L = Lay(); L.text((max(P[0], Q[0]) + 24, (P[1] + Q[1]) / 2), "13 km", IB, 42, an="lm"); L.put(im, al * ss(t, a("bat", 1, .6), a("bat", 1, .9)))
def three(im, xy, t):                                                                                       # Indonesia's three midnights, then how long it is
    al = fade(t, a("three", 0, .5), a("three", 2, .1), .2, .3)
    for i, (la, lo) in enumerate([(-4.4, 138.6), (-2.2, 120.6), (-.6, 101.8)]):
        s = t - a("three", 0, .65) - i * .32
        if s > 0 and al > 0: x, y, _ = xy(lo, la); L = Lay(); L.text((x, y), str(i + 1), GL, int(130 * (1 + .25 * math.exp(-s / .12)) * min(1, s / .1 + .3))); L.put(im, al * min(1, s / .15), 14, 2.4)
    al = fade(t, a("three", 2, -.1), z("three", d=.55), .25, .35)
    if al > 0:
        p, q = (np.array([math.cos(math.radians(la)) * math.cos(math.radians(lo)), math.cos(math.radians(la)) * math.sin(math.radians(lo)), math.sin(math.radians(la))]) for la, lo in ((5.89, 95.32), (-8.49, 140.40))); w_ = math.acos(p @ q); P = [(math.sin((1 - u) * w_) * p + math.sin(u * w_) * q) / math.sin(w_) for u in np.linspace(0, 1, 40)]; P = [xy(math.degrees(math.atan2(v[1], v[0])), math.degrees(math.asin(v[2])))[:2] for v in P]
        u = ss(t, a("three", 2, 0), a("three", 2, 1.5)); line(im, P, al, u, PAPER, 5); L = Lay()
        for v, k in ((P[0], 1), (P[-1], u > .98)): L.d.ellipse((v[0] - 9, v[1] - 9, v[0] + 9, v[1] + 9), fill=PAPER) if k else None
        L.put(im, al); y = xy(118, -13.2)[1]; L = Lay(); L.text((540, y + 20), "5,250 km", GL, 92); L.text((540, y + 92), "London to New York is 5,570 km", IB, 34, STONE); L.put(im, al * ss(t, a("three", 2, .5), a("three", 2, .9)), 13, 2.4)
def times(im, xy, t):                                                                                       # which one is yours?
    al = fade(t, a("ask", 0, .7), END + .1, .3, .4)
    for i, (la, lo) in enumerate([(-10.6, 134.5), (11.0, 130.0), (12.8, 106.6), (25.6, 92.6)]):
        s = t - a("ask", 0, .75) - i * .30
        if s > 0 and al > 0: x, y, _ = xy(lo, la); L = Lay(); x = min(max(x, 92), W - 92); L.text((x, y), ("15:00", "16:00", "17:00", "17:30")[i], IB, 48, light(BAND[i + 1], .62)); L.put(im, al * min(1, s / .2), 10, 2.6)
ORD = ["", "First midnight", "Second midnight", "Third midnight", "Fourth and last midnight"]
def digits(L, s, x, y=390):
    for ch in s: w = 46 if ch == ":" else 92; L.text((x + w / 2, y), ch, GL, 150); x += w
    return x
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, END - .3, END)); hook(im, 1 - ss(t, DRAIN - .1, DRAIN + .3))
    al = fade(t, DRAIN + .35, a("ask", 0, .15), .35, .35) * (1 - fade(t, a("old", 1, -.5), OUT + .35, .3, .3))
    if al > .004:
        h = clock(t); m = int(round(h * 60 + .2)) if t < T[1] + .02 else int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; n = max(sum(t >= q for q in T[1:]), 1); L = Lay(); L.text((540, 282), ORD[n], GL, 56, light(BAND[n])); x = digits(L, s, 262); L.text((x + 18, 388), "GMT", IB, 46, an="lm"); L.text((x + 18, 432), "31 Dec", IB, 30, STONE, an="lm")
        for i in range(N):
            cx = 540 + (i - 1.5) * 62; p = ss(t, T[i + 1], T[i + 1] + .3); r_ = 11 + 5 * p + 9 * math.exp(-max(t - T[i + 1], 0) / .25) * (t >= T[i + 1]); L.d.ellipse((cx - r_, 500 - r_, cx + r_, 500 + r_), fill=BAND[i + 1] + (255,) if p > .5 else (40, 34, 62, 255), outline=BAND[i + 1] + (255,), width=3)
        L.put(im, al)
    al = fade(t, a("old", 1, -.2), OUT + .1, .3, .3)                                                        # 1981: half past eleven, then midnight, in the same moment
    if al > .004:
        L = Lay(); L.text((540, 282), "Singapore, New Year's Eve 1981", GL, 56, light(BAND[2])); q = t >= JUMP; k = math.exp(-(t - JUMP) / .16) if q else 0; m = 29 if t < a("old", 2, .9) else 30; digits(L, "00:00" if q else f"23:{m}", 333, 390 - 26 * k); L.text((540, 500), "midnight, half an hour early (16:00 GMT)" if q else "Singapore time (" + ("16:00" if m == 30 else "15:59") + " GMT)", IB, 34, GOLD if q else STONE); L.put(im, al)
    al = fade(t, a("ask", 0, .15), END + .1, .35, .35); L = Lay(); L.text((540, 320), "Which midnight", GL, 116); L.text((540, 440), "is yours?", GL, 116, GOLD); L.text((540, 536), "all times GMT, 31 December 2026", IB, 32, STONE); L.put(im, al)
def hook(im, al, y=0):
    L = Lay(); L.text((540, 318 + y), "South East Asia", GL, 134); L.text((540, 442 + y), "gets New Year in", GL, 104); L.text((540, 562 + y), "the wrong order", GL, 126, GOLD); L.put(im, al, 13)
def caps(im, t):
    Q = cached("caps", lambda: [(s, *K[n][i]) for n, ph in script.LINES if n != "hook" for i, s in enumerate(ph)])
    for i, (s, p, q) in enumerate(Q):
        e = min(q + .45, Q[i + 1][1] - .06) if i + 1 < len(Q) else q + .6
        if p - .08 <= t < e and t < END: L = Lay(); L.text((540, 1566), s, IB, 46 if F(IB, 46).getlength(s) < 880 else 41); L.put(im, ss(t, p - .08, p + .08))
def beacon(im, xy, t):                                                                                      # a tiny place needs a light of its own: a warm glow and slow rings on the sea
    g = np.zeros((H, W, 3), np.float32); Y, X = cached("yx", lambda: np.mgrid[0:H, 0:W].astype(np.float32)); hit = 0
    for k, la, lo, q in ((1, -8.56, 125.57, z("first", d=.6)), (2, 1.3, 103.82, z("two", d=.5))):
        al = fade(t, T[1] if k == 1 else a('two', 1, .1), q, .25, .8) * (.6 if k == 1 else 1)
        if al <= 0: continue
        hit = 1; x, y, _ = xy(lo, la); d = np.hypot(X - x, Y - y); s = t - (T[1] if k == 1 else a('two', 1, .1)); S = rad_(t) / 2400; c = np.array(light(BAND[k], .2), np.float32); br = 1 + .12 * math.sin(s * 3.1); g += (c * al)[None, None] * (np.exp(-(d / (34 * S + 8)) ** 2) * .9 * br + np.exp(-d / (120 * S + 20)) * .62 * br + 1.1 * math.exp(-s / .5) * np.exp(-(d / (260 * S)) ** 2))[..., None]
        for j in range(5):
            u = (s - j * 1.15) / 3.2
            if 0 < u < 1: r_ = (30 + 430 * (1 - (1 - u) ** 1.7)) * S; g += (c * al * .55 * (1 - u) ** 1.4)[None, None] * np.exp(-((d - r_) / (3 + 5 * u)) ** 2)[..., None]
    if not hit: return im
    q = np.asarray(im.convert("RGB"), np.float32); m = g.max(-1, keepdims=True) + 1e-3; g = g * (238 * (1 - np.exp(-m / 238)) / m); return Image.fromarray((255 - (255 - q) * (255 - g) / 255).astype(np.uint8)).convert("RGBA")
def globe(t):
    fo = fade(t, a("three", 0, -.1), z("three", d=.6), .4, .5); im, xy = E.earth(t, lon_(t), lat_(t), rad_(t), sunclock(t), cy_(t), on(t), fo); im = beacon(im, xy, t); x, y, d = xy(103.82, 1.3); sh = fire.show(x, y - 10, t, a("two", 1, .5), 9, 84, 4, .42, .8)
    if t < z("two", d=1.6) and sh: im = fire.fireworks(im, sh, (540, cy_(t), rad_(t)))
    return im, xy
NEAR = ((1.31, 104.011), (1.191, 104.014))
LIT = lambda t: [(30, 5, 1 - ss(t, a("old", 1, -.2), a("old", 1, .7))), (t - JUMP, .55, 1.)]
def shade(im, k, low=None): y = np.arange(H, dtype=np.float32); s = (np.maximum(np.clip((640 - y) / 420, 0, 1) * .72 * k, np.clip((y - 1430) / 260, 0, 1) * .66 * (k if low is None else low)))[:, None, None]; q = np.asarray(im.convert("RGB"), np.float32); return Image.fromarray((q * (1 - s) + np.array(E.BG, np.float32) * s).astype(np.uint8)).convert("RGBA")
def scene(t):
    v = ss(t, IN + .1, IN + .6) * (1 - ss(t, OUT, OUT + .5)); g = s = None                                  # the strait dissolves in and out: no diving
    if v < .999: g, xy = globe(t); g = shade(g, max(ss(rad_(t), 760, 1100), .95 * (1 - ss(t, SWEEP - .5, SWEEP + .3))), ss(rad_(t), 760, 1100) * ss(t, DRAIN, DRAIN + .6)); east(g, xy, t); labels(g, xy, t); three(g, xy, t); times(g, xy, t)
    if v > .001: u = (t - IN) / (OUT - IN); s, xs = ST.strait(t, 103.90 - .015 * u, 1.215 + .02 * u, .90 - .13 * u, LIT(t), 1100); s = shade(s, 1); gap(s, xs, t); labels(s, xs, t, 1)
    return g if s is None else s if g is None else Image.blend(g, s, v)
def frame(t):
    if t >= END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    im = scene(t); head(im, t); caps(im, t); q = np.asarray(im.convert("RGB"), np.float32); k = ss(t, END - .40, END); return (q * (1 - k) + np.array(E.BG, np.float32) * k).astype(np.uint8)
def cover(): im, _ = E.earth(.8, 117, 5.5, 980, 17.5, 1130, lambda k, d: (np.ones_like(d), np.full_like(d, .12))); im = shade(im, 1); hook(im, 1, 30); L = Lay(); L.text((290, 1500), "warmsector.com", IB, 38, STONE); L.put(im, 1); return im.convert("RGB")
def chunk(i, n, out):
    import imageio_ffmpeg
    N = int(round(END * FPS)); p, q = N * i // n, N * (i + 1) // n; f = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-profile:v", "high", "-level", "4.1", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "15360", out], stdin=subprocess.PIPE)
    for k in range(p, q): f.stdin.write(frame(k / FPS).tobytes())
    f.stdin.close(); sys.exit(f.wait())
if __name__ == "__main__":
    if sys.argv[1] == "plan": print("dur", DUR, "end", round(END, 2), "midnights", [round(x, 2) for x in T]); [print(f"{q[0]:28} {q[4] - q[3]:.1f} s") for q in LAB]
    elif sys.argv[1] == "chunk": chunk(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else: [Image.fromarray(frame(float(t))).resize((720, 1280), Image.LANCZOS).save(f"{sys.argv[2]}/t{float(t):06.2f}.jpg", quality=93) for t in sys.argv[3:]]
