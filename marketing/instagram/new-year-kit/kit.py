"""What the New Year films share: the solstice globe lit zone by zone as midnight arrives, close-ups, labels, clock, captions, runner chunks. A film sets up one Film and calls main()."""
import math, os, subprocess, sys, numpy as np, cv2
KIT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KIT); sys.path.append(os.path.abspath(KIT + "/../new-year-light"))
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import film as N, earthk as E, fire, close as CL
W, H, FPS = 1080, 1920, 30; PAPER, STONE, GOLD, CORAL = (246, 242, 235), (206, 202, 216), E.GOLD, (244, 156, 134); F, GL, IR, IB = N.F, N.GL, N.IR, N.IB
fire.PAL = [(fire.CREAM, fire.GOLD), (fire.GOLD, fire.AMBER), (fire.CREAM, fire.AMBER), (fire.GOLD, fire.CREAM)]; fire.KIND = ["peony", "chrys", "peony", "willow", "chrys", "peony", "chrys"]
def ss(t, p, q): u = min(max((t - p) / max(q - p, 1e-6), 0), 1); return u * u * (3 - 2 * u)
def fade(t, p, q, i=.35, o=.35): return ss(t, p, p + i) * (1 - ss(t, q - o, q))
class Lay:                                                                                                  # type with a soft shadow, never a box
    def __init__(s): s.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def text(s, xy, x, f, size, fill=PAPER, an="mm"): s.d.text(xy, x, font=F(f, size), fill=fill, anchor=an)
    def put(s, im, al, blur=11, k=2.3):
        if al < .004: return
        m = s.im.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda q: int(min(238, q * k) * al)); sh = Image.new("RGBA", (W, H), (9, 7, 20, 0)); sh.putalpha(m); im.alpha_composite(sh)
        if al < .999: s.im.putalpha(s.im.getchannel("A").point(lambda q: int(q * al)))
        im.alpha_composite(s.im)
def line(im, P, al, u=1., col=PAPER, w=4, glow=170):
    if al < .01 or u <= 0: return
    P = np.array(P, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, s[-1] * u, 160); P = np.stack([np.interp(q, s, P[:, i]) for i in (0, 1)], 1); c = np.zeros((H, W), np.uint8); cv2.polylines(c, [np.round(P * 16).astype(np.int32)], False, 255, w, cv2.LINE_AA, 4); g = np.clip(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 7) * 1.3, 0, glow)
    for m, k in ((g, (9, 7, 20)), (c, col)): o = Image.new("RGBA", (W, H), k + (0,)); o.putalpha(Image.fromarray((m * al).astype(np.uint8))); im.alpha_composite(o)
    return P[-1]
class Film:
    def __init__(s, name, script, clock, cams, zones, cuts=(), merge=0.):
        E.REGION[0] = name; s.K = script.marks(); s.script = script; s.DUR = s.K["dur"]; s.END = s.K["print"][0][0] - .45; s._g = np.arange(-4, s.DUR + 4, 1 / 30); s.cuts = list(cuts); s.zt = zones; s.merge = merge
        s.clock = lambda t, p=PchipInterpolator(*np.array(clock, float).T): float(p(min(max(t, clock[0][0]), clock[-1][0])))
        s.cams = [[s.glide([(k[0], k[i]) for k in c], .5, i == 3) for i in (1, 2, 3, 4)] for c in cams]
    def glide(s, keys, sg, log=False): x, y = np.array([(-4, keys[0][1])] + sorted(keys) + [(s.DUR + 4, keys[-1][1])], float).T; y = np.log(y) if log else y; w = gaussian_filter1d(PchipInterpolator(x, y)(s._g), sg * 30, mode="nearest"); return lambda t: float(np.exp(np.interp(t, s._g, w)) if log else np.interp(t, s._g, w))
    def shot(s, t): return sum(t >= c for c in s.cuts)
    def lit(s, t):
        def f(mid):
            if s.merge: ids, m0 = N._C["zones"]                                                              # nothing east of here matters to this film: one wash of light, no lines
            T0 = N.cached("reach", lambda: np.array([s.zt(max(float(m), s.merge)) if m >= 9 else 999. for m in mid])); q = t - T0; o = np.clip(q / .9, 0, 1); return o * o * (3 - 2 * o), np.where(q > 0, np.clip(q / .25, 0, 1) * np.exp(-np.clip(q, 0, None) / .8) * .7, 0), 0. if t < s.lines else .55 * ss(t, s.lines, s.lines + 1)
        if "zones" not in N._C:
            z = np.load(os.path.join(N.HERE, "zones", "zones.npz")); ids, mid = z["ids"].copy(), z["mid"].copy()
            if s.merge: k = [i for i, m in enumerate(mid) if 9 <= m <= s.merge]; ids[np.isin(ids, k)] = k[0]; mid[k[0]] = s.merge
            N._C["zones"] = (ids, mid)
        return f
    def globe(s, t, i):
        lo, la, R, cy = (c(t) for c in s.cams[i]); im, xy = E.earth(t, lo, la, R, s.clock(t), cy, s.lit(t)); return im, xy, R, cy
    def world(s, t):                                                                                         # one globe, or two dissolving into each other
        i = s.shot(t); r = s.globe(t, i)
        for j, c in enumerate(s.cuts):
            d = (t - c) / .5 + .5
            if 0 < d < 1: a, b = (r if k == i else s.globe(t, k) for k in (j, j + 1)); u = d * d * (3 - 2 * d); return Image.blend(a[0], b[0], u), r[1], r[2], r[3]
        return r
def beacon(im, xy, lo, la, s, al, S=1., rings=True, col=GOLD):                                              # a tiny place needs a light of its own
    x, y, d = xy(lo, la)
    if al < .01 or d < .1 or s < 0: return im
    Y, X = N.cached("yx", lambda: np.mgrid[0:H, 0:W].astype(np.float32)); r = np.hypot(X - x, Y - y); c = np.array(col, np.float32); g = (c * al)[None, None] * (np.exp(-(r / (30 * S)) ** 2) * .9 * (1 + .12 * math.sin(s * 3.1)) + np.exp(-r / (90 * S)) * .5 + .9 * math.exp(-s / .5) * np.exp(-(r / (200 * S)) ** 2))[..., None]
    for j in range(6 if rings else 1):
        u = (s - j * 1.25) / 3.2
        if 0 < u < 1: R_ = (24 + 300 * (1 - (1 - u) ** 1.7)) * S; g = g + (c * al * .5 * (1 - u) ** 1.4)[None, None] * np.exp(-((r - R_) / (3 + 4 * u)) ** 2)[..., None]
    q = np.asarray(im.convert("RGB"), np.float32); m = g.max(-1, keepdims=True) + 1e-3; g = g * (238 * (1 - np.exp(-m / 238)) / m); return Image.fromarray((255 - (255 - q) * (255 - g) / 255).clip(0, 255).astype(np.uint8)).convert("RGBA")
def label(im, xy, t, n, la, lo, p, q, side, sub, lift=0, dot=True, col=GOLD, size=42):
    al = fade(t, p, q, .3, .35)
    if al < .01: return
    x, y, d = xy(lo, la)
    if d < .1: return
    L = Lay(); f1, f2 = F(IB, size), F(IB, 32); w = max(f1.getlength(n), f2.getlength(sub) if sub else 0); cx, cy = {"r": (x + 34 + w / 2, y + lift), "l": (x - 34 - w / 2, y + lift), "a": (x, y - 78 - lift), "b": (x, y + 78 + lift)}[side]; cx = min(max(cx, 46 + w / 2), W - (130 if cy > 900 else 46) - w / 2); s = t - p
    if dot: rr = 11 + 46 * (1 - math.exp(-s / .8)); L.d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=col + (int(220 * math.exp(-s / .9)),), width=3); L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=col, outline=PAPER, width=3)
    L.text((cx, cy - (19 if sub else 0)), n, IB, size); sub and L.text((cx, cy + 25), sub, IB, 32, col); L.put(im, al)
def shows(im, sh, disc):
    sh = [q for a in sh for q in a]; return fire.fireworks(im, sh, disc) if sh else im
def shade(im, k, low=None):
    y = np.arange(H, dtype=np.float32); s = (np.maximum(np.clip((660 - y) / 420, 0, 1) * .74 * k, np.clip((y - 1430) / 260, 0, 1) * .66 * (k if low is None else low)))[:, None, None]; q = np.asarray(im.convert("RGB"), np.float32); return Image.fromarray((q * (1 - s) + np.array(E.BG, np.float32) * s).astype(np.uint8)).convert("RGBA")
def digits(L, s, cx, y, tail="", under="", size=150):
    w = lambda ch: size * (.31 if ch == ":" else .613); a, b = F(IB, 46).getlength(tail), F(IB, 32).getlength(under); full = sum(map(w, s)) + 18 + max(a, b); x = cx - full / 2
    for ch in s: L.text((x + w(ch) / 2, y), ch, GL, size); x += w(ch)
    L.text((x + 18, y - 3 - (0 if under else -18)), tail, IB, 46, an="lm"); under and L.text((x + 18, y + 42), under, IB, 32, STONE, an="lm")
def caps(im, t, S):
    Q = N.cached("caps", lambda: [(s, *S.K[n][i]) for n, ph in S.script.LINES if n != "hook" for i, s in enumerate(ph)])
    for i, (s, p, q) in enumerate(Q):
        e = min(q + .45, Q[i + 1][1] - .06) if i + 1 < len(Q) else q + .6
        if p - .08 <= t < e and t < S.END: L = Lay(); L.text((540, 1566), s, IB, 46 if F(IB, 46).getlength(s) < 880 else 40); L.put(im, ss(t, p - .08, p + .08))
def finish(im, t, S): q = np.asarray(im.convert("RGB"), np.float32); k = ss(t, S.END - .40, S.END); return (q * (1 - k) + np.array(E.BG, np.float32) * k).astype(np.uint8)
def main(S, frame, cover, argv):
    cv2.setNumThreads(1); import imageio_ffmpeg
    if argv[1] == "chunk":
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        i, n, out = int(argv[2]), int(argv[3]), argv[4]; C = int(round(S.END * FPS)); p, q = C * i // n, C * (i + 1) // n; f = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-profile:v", "high", "-level", "4.1", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "15360", out], stdin=subprocess.PIPE)
        frame((p + q) / 2 / FPS)                                                                              # warm the shared pictures before forking
        with ProcessPoolExecutor(int(os.environ.get("POOL", 4)), mp_context=mp.get_context("fork")) as pool:
            for k in pool.map(frame, [k / FPS for k in range(p, q)], chunksize=2): f.stdin.write(k.tobytes())
        f.stdin.close(); sys.exit(f.wait())
    elif argv[1] == "cover": cover().save(argv[2], quality=95)
    else: [Image.fromarray(frame(float(t))).resize((720, 1280), Image.LANCZOS).save(f"{argv[2]}/t{float(t):06.2f}.jpg", quality=93) for t in argv[3:]]
