"""South America gets New Year five times. py film.py still OUT t t | chunk i n out.mp4 | plan. Timed by voice/marks.json."""
import json, math, os, subprocess, sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import globe_sa as E, script
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(HERE + "/../../.."); sys.path.append(os.path.abspath(HERE + "/../new-year-light")); import fire
W, H, FPS = 1080, 1920, 30; PAPER, STONE, GOLD, BAND = E.PAPER, E.STONE, E.GOLD, E.BAND; cached = E.cached
fire.PAL = [(fire.CREAM, fire.GOLD), (fire.GOLD, fire.AMBER), (fire.CREAM, fire.CORAL), (fire.GOLD, fire.CREAM)]; fire.KIND = ["peony", "chrys", "peony", "willow", "chrys", "peony", "chrys"]
GL, IR, IB = ROOT + "/brand/fonts/Gloock-Regular.ttf", ROOT + "/studio/jobs/history/fonts/static/Inter-Regular.ttf", ROOT + "/studio/jobs/history/fonts/static/Inter-Bold.ttf"; F = lambda f, s: cached((f, s), lambda: ImageFont.truetype(f, s))
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d; DUR = K["dur"]; END = a("print") - .45
def ss(t, p, q): u = min(max((t - p) / max(q - p, 1e-6), 0), 1); return u * u * (3 - 2 * u)
def fade(t, p, q, i=.35, o=.35): return ss(t, p, p + i) * (1 - ss(t, q - o, q))
# the film time each midnight arrives
T = [0, a("first", 0, .45), a("big", 1, .05), a("ama", 0, .7), a("west", 0, .35), a("gal", 1, .1)]; DRAIN = z("hook", d=.95); SWEEP = 2.35                     # the opening: a day and a sunset sweep over the still globe, then the five colours light
_clock = PchipInterpolator(*np.array([(0, 30.), (DRAIN, 30.), (DRAIN + .05, 23.0), (T[1], 26), (z("rio"), 26.02), (T[2], 27), (z("tip"), 27.05), (T[3], 28), (z("ama"), 28.05), (T[4], 29), (z("four"), 29.05), (T[5], 30), (DUR + 1, 30.02)]).T)
def clock(t): return 30. if t < DRAIN else float(_clock(t))
def sunclock(t):
    if t < SWEEP: u = t / SWEEP; return 8.9 + 17.7 * (.55 * u + .45 * u * u * (3 - 2 * u))
    return 26.6 if t < DRAIN else max(clock(t), 26.6) if t > T[1] else 26.6                      # the sky keeps night over the continent at both ends
SPREAD = [0, .1, 13., 1.1, 7., .1]                                                                          # degrees a second, out from the towns
def on(t):
    def f(k, d):
        q = t - T[k] + (max(t - T[4] + .6, 0) * 2.5 if k == 3 else 0) - d / SPREAD[k]; o = np.clip(q / .55, 0, 1); o = o * o * (3 - 2 * o); e = np.where(q > 0, np.exp(-np.clip(q, 0, None) / .45), 0) * np.clip(q / .12, 0, 1) * .8
        if t < DRAIN + 1.6:                                                                                 # the opening: all five alight, a pulse running west, then they go out from west to east
            back = DRAIN + (5 - k) * .13; r0 = SWEEP - .1 + (k - 1) * .24; o = np.full_like(d, ss(t, r0, r0 + .3) * (1 - ss(t, back, back + .5))); p = t - r0; e = np.full_like(d, .75 * math.exp(-max(p, 0) / .5) * min(max(p, 0) / .12, 1)) * o
            if k == 1 and t > T[1]: o = np.maximum(o, ss(t, T[1], T[1] + .5))
        if t > a("ask"): p = t - a("ask") - (k - 1) * .32; e = e + .55 * math.exp(-max(p, 0) / .5) * min(max(p, 0) / .12, 1)
        return o.astype(np.float32), e.astype(np.float32)
    return f
_g = np.arange(-4, DUR + 4, 1 / 30)
def glide(keys, s, log=False):
    x, y = np.array([(-4, keys[0][1])] + sorted(keys) + [(DUR + 4, keys[-1][1])], float).T; y = np.log(y) if log else y; w = gaussian_filter1d(PchipInterpolator(x, y)(_g), s * 30, mode="nearest"); return lambda t: float(np.exp(np.interp(t, _g, w)) if log else np.interp(t, _g, w))
#        time                   lon    lat     R    centre y
CAM = [(0, -62.5, -22.5, 830, 1085), (DRAIN - .1, -61.5, -22.5, 850, 1085), (a("first", 0, .9), -35.5, -7.5, 3000, 1040), (z("first"), -36.0, -8.5, 2650, 1040), (a("rio", 1), -40.5, -14.0, 1650, 1040), (z("rio"), -41.0, -14.5, 1600, 1040),
       (a("big", 1), -55.5, -25.0, 1010, 1040), (z("big"), -58.0, -25.5, 1040, 1040), (a("tip", 1), -66.5, -56.0, 1650, 1010), (z("tip"), -68.0, -56.6, 1720, 1010), (a("ama", 1), -61.5, -5.5, 1700, 1040), (z("ama"), -62.5, -5.5, 1560, 1040),
       (a("west", 0, 1.0), -70.0, -4.0, 1330, 1040), (z("west"), -69.0, -5.5, 1290, 1040), (a("four", 0, .7), -55.0, -13.0, 1080, 1060), (z("four"), -56.0, -13.0, 1080, 1060), (a("gal", 1, .1), -86.5, -2.0, 1900, 1040), (z("gal"), -87.0, -2.2, 1840, 1040), (a("ask", 0, 1.0), -62.0, -22.5, 830, 1085), (DUR, -61.0, -22.5, 850, 1085)]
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
G_ = lambda k: f"midnight ({k + 1:02d}:00 GMT)"
#          name                    lat     lon     from             to                 side: r l a b, lift, second line, colour
LAB = [("Fernando de Noronha", -3.85, -32.42, T[1] + .1, z("first", d=1.1), "b", 0, G_(1), 1), ("Rio de Janeiro", -22.9, -43.2, a("rio", 1, -.5), z("rio", d=.9), "l", 0, "still 11pm (02:00 GMT)", 2),
       ("Rio de Janeiro", -22.9, -43.2, T[2] + .1, z("big", d=.15), "a", 6, G_(2), 2), ("Buenos Aires", -34.6, -58.4, T[2] + .45, z("big", d=.15), "r", 30, "midnight", 2), ("Santiago", -33.45, -70.67, T[2] + .8, z("big", d=.15), "l", 10, "midnight", 2),
       ("Ushuaia, Argentina", -54.8, -68.3, a("tip", 0, .9), z("tip", d=.5), "a", 0, "midnight, and still twilight", 2), ("Antarctica", -67.3, -66.5, a("tip", 1, .9), z("tip", d=.5), "a", 0, "still daylight", 1),
       ("Manaus, Brazil", -3.1, -60.02, T[3] + .15, z("ama", d=.3), "a", 0, G_(3), 3), ("The Amazon rainforest", -8.3, -64.2, a("ama", 1, .3), z("ama", d=.35), "b", 0, "hardly a light", 3),
       ("Bogotá", 4.7, -74.07, T[4] + .1, z("west", d=.45), "a", 0, G_(4), 4), ("Quito", -.2, -78.5, T[4] + .5, z("west", d=.45), "l", 0, "midnight", 4), ("Lima", -12.05, -77.04, T[4] + .9, z("west", d=.45), "l", 0, "midnight", 4), ("Rio Branco, Brazil", -9.97, -67.8, T[4] + 1.5, z("west", d=.45), "r", 30, "midnight", 4),
       ("Galápagos Islands, Ecuador", -.75, -91.1, T[5] + .1, z("gal", d=.35), "b", 70, G_(5), 5)]
def labels(im, xy, t):
    for n, la, lo, p, q, side, lift, sub, k in LAB:
        al = fade(t, p, q, .3, .35)
        if al < .01: continue
        x, y, d = xy(lo, la)
        if d < .1: continue
        L = Lay(); c = light(BAND[k], .58); f1, f2 = F(IB, 42), F(IB, 31); w = max(f1.getlength(n), f2.getlength(sub)); cx, cy = {"r": (x + 34 + w / 2, y + lift), "l": (x - 34 - w / 2, y + lift), "a": (x, y - 78 - lift), "b": (x, y + 78 + lift)}[side]; cx = min(max(cx, 46 + w / 2), W - (130 if cy > 900 else 46) - w / 2)
        s = t - p; rr = 11 + 46 * (1 - math.exp(-s / .8)); L.d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=c + (int(220 * math.exp(-s / .9)),), width=3)
        L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=c, outline=PAPER, width=3); L.text((cx, cy - 19), n, IB, 42); L.text((cx, cy + 23), sub, IB, 31, c); L.put(im, al)
def brazil(im, xy, t):                                                                                      # Brazil's outline lights up, then its four midnights are counted
    al = fade(t, a("four", 0, -.15), z("four", d=.55), .2, .4)
    if al <= 0: return
    P = cached("bra", lambda: np.array(json.load(open(HERE + "/data/brazil.json")))); u = ss(t, a("four", 0, -.15), a("four", 0, 1.1)); q = np.array([xy(*p)[:2] for p in P[:max(2, int(len(P) * u))]]); c = np.zeros((H, W), np.uint8); cv2.polylines(c, [np.round(q * 16).astype(np.int32)], u >= 1, 255, 6, cv2.LINE_AA, 4)
    g = np.clip(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 9) * 1.5, 0, 200); o = Image.new("RGBA", (W, H), GOLD + (0,)); o.putalpha(Image.fromarray((g * al).astype(np.uint8))); im.alpha_composite(o); o = Image.new("RGBA", (W, H), (255, 246, 226, 0)); o.putalpha(Image.fromarray((c * al).astype(np.uint8))); im.alpha_composite(o)
    for i, (la, lo) in enumerate([(-3.85, -32.42), (-12.5, -46.5), (-6.2, -61.0), (-8.6, -71.3)]):
        s = t - a("four", 0, .25) - i * .30
        if s > 0: x, y, _ = xy(lo, la); L = Lay(); x -= 12 if i == 0 else 0; y -= 84 if i == 0 else 0; L.d.ellipse((x + 2, y + 74, x + 22, y + 94), fill=BAND[1], outline=PAPER, width=3) if i == 0 else None; L.text((x, y), str(i + 1), GL, int(118 * (1 + .25 * math.exp(-s / .12)) * min(1, s / .1 + .3))); L.put(im, al * min(1, s / .15), 14, 2.4)
def times(im, xy, t):                                                                                       # which one is yours?
    al = fade(t, a("ask", 0, .7), END + .1, .3, .4)
    for i, (la, lo) in enumerate([(.6, -35.2), (-13.5, -46.0), (-4.6, -60.6), (-9.8, -75.6), (-5.0, -88.6)]):
        s = t - a("ask", 0, .75) - i * .30
        if s > 0 and al > 0: x, y, _ = xy(lo, la); L = Lay(); x = min(max(x, 92), W - 92); L.text((x, y), f"{i + 2:02d}:00", IB, 46, light(BAND[i + 1], .62)); L.put(im, al * min(1, s / .2), 10, 2.6)
ORD = ["", "First midnight", "Second midnight", "Third midnight", "Fourth midnight", "Fifth and last midnight"]
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, END - .3, END))
    hook(im, 1 - ss(t, DRAIN - .1, DRAIN + .3))
    al = fade(t, DRAIN + .35, a("ask", 0, .15), .35, .35)
    if al > .004:
        h = clock(t); m = int(round(h * 60 + .2)) if t < T[1] + .02 else int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; n = max(sum(t >= q for q in T[1:]), 1); L = Lay(); L.text((540, 282), ORD[n], GL, 56, light(BAND[n])); x = 278
        for ch in s: w = 46 if ch == ":" else 92; L.text((x + w / 2, 390), ch, GL, 150); x += w
        L.text((x + 18, 412), "GMT", IB, 46, an="lm")
        for i in range(5):
            cx = 540 + (i - 2) * 62; p = ss(t, T[i + 1], T[i + 1] + .3); r_ = 11 + 5 * p + 9 * math.exp(-max(t - T[i + 1], 0) / .25) * (t >= T[i + 1]); L.d.ellipse((cx - r_, 500 - r_, cx + r_, 500 + r_), fill=BAND[i + 1] + (255,) if p > .5 else (40, 34, 62, 255), outline=BAND[i + 1] + (255,), width=3)
        L.put(im, al)
    al = fade(t, a("ask", 0, .15), END + .1, .35, .35); L = Lay(); L.text((540, 320), "Which midnight", GL, 116); L.text((540, 440), "is yours?", GL, 116, GOLD); L.text((540, 536), "all times GMT, 1 January 2027", IB, 32, STONE); L.put(im, al)
def hook(im, al, y=0):
    L = Lay(); L.text((540, 318 + y), "South America", GL, 142); L.text((540, 442 + y), "gets New Year", GL, 112); L.text((540, 562 + y), "five times", GL, 134, GOLD); L.put(im, al, 13)
def caps(im, t):
    Q = cached("caps", lambda: [(s, *K[n][i]) for n, ph in script.LINES if n != "hook" for i, s in enumerate(ph)])
    for i, (s, p, q) in enumerate(Q):
        e = min(q + .45, Q[i + 1][1] - .06) if i + 1 < len(Q) else q + .6
        if p - .08 <= t < e and t < END: L = Lay(); L.text((540, 1566), s, IB, 46 if F(IB, 46).getlength(s) < 880 else 41); L.put(im, ss(t, p - .08, p + .08))
def beacon(im, xy, t):                                                                                      # a tiny place needs a light of its own: a warm glow and slow rings on the sea
    g = np.zeros((H, W, 3), np.float32); Y, X = cached("yx", lambda: np.mgrid[0:H, 0:W].astype(np.float32)); hit = 0
    for k, la, lo, q in ((1, -3.85, -32.42, z("rio", d=.8)), (5, -.6, -90.9, z("gal", d=.9))):
        al = fade(t, T[k], q, .25, .8)
        if al <= 0: continue
        hit = 1; x, y, _ = xy(lo, la); d = np.hypot(X - x, Y - y); s = t - T[k]; S = rad_(t) / 2400; c = np.array((255, 200, 112) if k == 1 else light(BAND[k], .12), np.float32); br = 1 + .12 * math.sin(s * 3.1); g += (c * al)[None, None] * (np.exp(-(d / (34 * S + 8)) ** 2) * .9 * br + np.exp(-d / (120 * S + 20)) * .62 * br + 1.1 * math.exp(-s / .5) * np.exp(-(d / (260 * S)) ** 2))[..., None]
        for j in range(5):
            u = (s - j * 1.15) / 3.2
            if 0 < u < 1: r_ = (30 + 430 * (1 - (1 - u) ** 1.7)) * S; g += (c * al * .55 * (1 - u) ** 1.4)[None, None] * np.exp(-((d - r_) / (3 + 5 * u)) ** 2)[..., None]
    if not hit: return im
    q = np.asarray(im.convert("RGB"), np.float32); m = g.max(-1, keepdims=True) + 1e-3; g = g * (238 * (1 - np.exp(-m / 238)) / m); return Image.fromarray((255 - (255 - q) * (255 - g) / 255).astype(np.uint8)).convert("RGBA")
def globe(t):
    im, xy = E.earth(t, lon_(t), lat_(t), rad_(t), sunclock(t), cy_(t), on(t)); sh = []
    for la, lo, dx, dy, t0, sd, r_, n in ((-22.9, -43.2, 60, -20, .1, 9, 120, 4), (-34.6, -58.4, 40, 0, .45, 12, 105, 3), (-33.45, -70.67, -40, 0, .8, 10, 105, 3)):
        x, y, d = xy(lo, la); sh += fire.show(x + dx, y + dy, t, T[2] + t0, sd, r_, n, .42, .8) if d > .2 else []
    im = beacon(im, xy, t)
    if sh: im = fire.fireworks(im, sh, (540, cy_(t), rad_(t)))
    y = np.arange(H, dtype=np.float32); s = (np.maximum(np.clip((640 - y) / 420, 0, 1) * (.72 + .12 * fade(t, a('tip'), z('tip', d=.6), .8, .8)), np.clip((y - 1430) / 260, 0, 1) * .66 * (1 - .55 * fade(t, a('tip'), z('tip', d=.6), .8, .8))) * ss(rad_(t), 760, 1100))[:, None, None]; q = np.asarray(im.convert("RGB"), np.float32); im = Image.fromarray((q * (1 - s) + np.array(E.BG, np.float32) * s).astype(np.uint8)).convert("RGBA")
    brazil(im, xy, t); labels(im, xy, t); times(im, xy, t); return im
def frame(t):
    if t >= END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    im = globe(t); head(im, t); caps(im, t); q = np.asarray(im.convert("RGB"), np.float32); k = ss(t, END - .40, END); return (q * (1 - k) + np.array(E.BG, np.float32) * k).astype(np.uint8)
def cover(): im, _ = E.earth(.8, -62, -22.5, 850, 26.6, 1110, lambda k, d: (np.ones_like(d), np.full_like(d, .12))); hook(im, 1, 30); L = Lay(); L.text((760, 1500), "warmsector.com", IB, 38, STONE); L.put(im, 1); return im.convert("RGB")
def chunk(i, n, out):
    import imageio_ffmpeg
    N = int(round(END * FPS)); p, q = N * i // n, N * (i + 1) // n; f = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-profile:v", "high", "-level", "4.1", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "15360", out], stdin=subprocess.PIPE)
    for k in range(p, q): f.stdin.write(frame(k / FPS).tobytes())
    f.stdin.close(); sys.exit(f.wait())
if __name__ == "__main__":
    if sys.argv[1] == "plan": print("dur", DUR, "end", round(END, 2), "midnights", [round(x, 2) for x in T]); [print(f"{q[0]:28} {q[4] - q[3]:.1f} s") for q in LAB]
    elif sys.argv[1] == "chunk": chunk(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else: [Image.fromarray(frame(float(t))).resize((720, 1280), Image.LANCZOS).save(f"{sys.argv[2]}/t{float(t):06.2f}.jpg", quality=93) for t in sys.argv[3:]]
