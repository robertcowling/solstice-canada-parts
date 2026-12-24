"""film.py: Santa's smoothest route round tonight's jet stream. The globe part, timed to data/marks.json and data/words.json.
py film.py --stills OUT.jpg t t t | --one OUT.jpg t | --part i n OUTDIR | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G, sleigh as SL
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); RT = json.load(open(f"{HERE}/data/route.json")); STOPS, LEGS = RT["stops"], RT["legs"]
END = M["send_end"] + .65; GOLD, PAPER, ICEB, ROSE, GREY = (255, 214, 140), (255, 250, 242), (190, 222, 255), (255, 150, 190), (196, 200, 216)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after - .01)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def path(keys, t):
    from scipy.interpolate import PchipInterpolator
    k = np.array(keys, float); return PchipInterpolator(k[:, 0], k[:, 1:])(min(max(t, k[0, 0]), k[-1, 0]))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.9):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(8, 14, 40) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def strokes(im, L, blur=0., gain=1., solid=False):
    """L: (points, alphas, width, colour); light added, or painted when solid."""
    lay = np.zeros((H * 2, W * 2, 3), np.uint8)
    for pts, al, w, c in L:
        pts = np.asarray(pts); ok = (np.abs(pts[:, 0] - W / 2) < W) & (np.abs(pts[:, 1] - H / 2) < H)
        for i in range(len(pts) - 1):
            if al[i] > .015 and ok[i] and ok[i + 1]: cv2.line(lay, (int(pts[i][0] * 32), int(pts[i][1] * 32)), (int(pts[i + 1][0] * 32), int(pts[i + 1][1] * 32)), tuple(int(v * min(al[i], 1)) for v in c), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain
    if solid: k = np.clip(l.max(-1, keepdims=True) / 255, 0, 1); d = cv2.GaussianBlur(k, (0, 0), 5)[..., None]; im *= 1 - np.clip(d * .75, 0, .6); im *= 1 - k; im += l + (cv2.GaussianBlur(l, (0, 0), blur) * .9 if blur else 0); return
    im[:] = im + (l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.1 if blur else 0)) * (1 - im / 300).clip(.15, 1)
def dot(im, x, y, r, col, a):
    if a <= .01 or not (-60 < x < W + 60 and -60 < y < H + 60): return
    x0, x1, y0, y1 = max(0, int(x - r * 7)), min(W, int(x + r * 7)), max(0, int(y - r * 7)), min(H, int(y + r * 7)); Y, X = np.ogrid[y0:y1, x0:x1]; d = np.hypot(X + .5 - x, Y + .5 - y); s = im[y0:y1, x0:x1]
    if not s.size: return
    s *= 1 - (np.exp(-(d / (r * 2.1)) ** 2) * .45 * a)[..., None]; s += (np.exp(-(d / (r * 2.4)) ** 2) * .45 * a)[..., None] * A(*col); k = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * A(*col); k = (np.clip(r * .45 - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * 255
def left(b): n = [w for w in WORDS if w[0] >= b - .01]; return next((i + 1 for i, w in enumerate(n) if re.search(r"[.?!]$", w[2])), 9)
def phrases():
    o, cur = [], []
    for a, b, w in WORDS:
        cur.append((a, b, w)); n = len(" ".join(x[2] for x in cur))
        if re.search(r"[.?!]$", w) or w[-1] == "," and n > 12 or n > 25 and left(b) >= 3: o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["send"] - .1, 99)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET): k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 52 if font("Inter-Bold", 52).getlength(s) < 940 else 45, PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
def title(im, L, a, y=300, size=112, step=112):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular")
# ---------- the journey: u runs 0 to 6, one a leg
def leg(kind, u): k = min(int(u), 5); p = np.array(LEGS[k][kind]); q = (u - k) * (len(p) - 1); i = min(int(q), len(p) - 2); a, b = G.vec(*p[i]), G.vec(*p[i + 1]); v = a + (b - a) * (q - i); la, lo = G.ll(v / np.linalg.norm(v)); return float(la), float(lo)
def hour(u): return float(np.interp(u, range(7), [s[3] for s in STOPS]))
T_D, T_MID, T_S = M["desert"] - .1, word("midnight", M["desert"]), word("so", M["atlantic"])
FLY = [(0, 5.11), (M["why"], 5.19), (M["plan"], 5.19), (M["start"] - .35, 0), (M["start"] + 1.2, 0), (M["storms"] - .2, .75), (word("zealand"), 1.), (M["storms_end"] - .3, 1.72), (M["storms_end"] + .1, 2.0), (M["storms_end"] + .8, 3.0), (T_D, 3.97), (T_D + .3, 4.03), (T_MID - .1, 4.93), (T_MID + .6, 5.), (T_S + .1, 5.03), (M["atlantic_end"], 5.45), (word("angel"), 5.95), (word("falls", M["falls"]), 6.), (END + 1, 6.)]
def santa(t): return float(np.clip(np.interp(t, np.linspace(t - .35, t + .35, 15), [np.interp(x, *zip(*FLY)) for x in np.linspace(t - .35, t + .35, 15)]) * 0 + np.mean([np.interp(x, *zip(*FLY)) for x in np.linspace(t - .28, t + .28, 15)]), 0, 5.9999)) if not (M["plan"] - .3 < t < M["start"] + .35) else float(np.interp(t, *zip(*FLY)))
#      t, lat, lon (running on westwards), distance, screen y of the middle, tilt
CAM = [(0, 50.6, -9.5, .37, 1150, 17), (M["hook_end"], 49.0, -13.5, .47, 1130, 17), (M["why"] + 1.6, 42, -32, 1.75, 1050, 6), (M["why_end"], 40, -52, 1.82, 1050, 4), (M["plan"] + 1.1, 30, -62, 1.90, 1050, 1), (M["plan"] + 2.3, 18, -112, 1.85, 1050, 0), (M["plan_end"], 8, -150, 1.55, 1050, 0), (M["start"] + .5, 0, -160, 1.05, 1060, 6), (M["start_end"], -21, -174, 1.05, 1060, 6), (word("zealand"), -29, -192, 1.12, 1060, 4),
       (word("thunder"), -8, -205, 1.12, 1060, 4), (M["storms_end"] + .1, 6, -236, 1.15, 1060, 4), (M["storms_end"] + .85, -2, -262, 1.2, 1060, 3), (T_D, 0, -307, 1.2, 1060, 4), (T_D + .6, 0, -320, 1.15, 1060, 5), (word("jet", M["desert"]) + .15, 2, -341, 1.1, 1060, 6), (word("with", M["desert"]), 24, -352, 1., 1060, 9), (T_MID, 48, -355, .78, 1110, 14), (M["atlantic"] + .6, 45, -366, .88, 1100, 12), (word("rough"), 36, -391, 1.12, 1060, 6), (M["atlantic_end"], 30, -396, 1.12, 1060, 4), (word("angel"), 13, -416, .92, 1080, 8), (M["falls2_end"], 11, -418, .80, 1090, 10), (M["send"] + 1.3, 28, -404, 1.85, 1080, 0), (END + .5, 29, -400, 1.85, 1080, 0)]
def curve(cam, kind, u0, u1, up=.016):
    n = max(int((u1 - u0) * 170), 4); p = np.array([leg(kind, min(u, 5.9999)) for u in np.linspace(u0, u1, n)]); x, y, v = cam.many(p[:, 0], p[:, 1], up); return np.stack([x, y], 1), v.astype(float)
def dashed(cam, k, a, col=GREY, w=4.4, u1=1.):
    pts, v = curve(cam, "direct", k, k + u1); s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; return (pts, v * a * ((s % 30) < 17), w, col)
def gust(im, cam, t, u, a):
    """The headwind itself, streaming at Santa along the straight way."""
    la, lo = leg("direct", u); la2, lo2 = leg("direct", u + .02); x, y, _ = cam.project(la, lo, .016); x2, y2, _ = cam.project(la2, lo2, .016); d = np.array((x - x2, y - y2)); d /= np.hypot(*d) + 1e-6; n = np.array((-d[1], d[0])); L = []; r = np.random.default_rng(4)
    for i in range(34): o, ph, l = r.uniform(-120, 120), r.random(), r.uniform(70, 170); q = (ph + t * 1.5) % 1; c = np.array((x, y)) - d * 340 + d * 520 * q + n * o; p = np.linspace(0, 1, 8)[:, None]; L.append((c + d * l * p, np.sin(np.pi * p[:, 0]) * math.sin(math.pi * q) * a, 3.2, (236, 246, 255)))
    strokes(im, L, 6)
# name, u it is reached, time on, time off, side, dx, dy
GM = {0: "10:00 GMT", 1: "11:00 GMT", 2: "16:00 GMT", 3: "17:00 GMT", 4: "20:00 GMT", 5: "Midnight GMT", 6: "04:00 GMT"}; NAME = ["Kiritimati", "Auckland", "Manila", "Christmas Island", "Seychelles", "Britain", "Angel Falls"]
LAB = [(0, M["start"] - .1, M["storms"] + .1, 0, -128), (1, M["start_end"] - .1, M["storms"] + 2.2, 60, 78), (2, word("thunder"), M["storms_end"] + 1.1, 0, -100), (3, M["storms_end"] - .2, T_D + .5, 30, 74), (4, M["storms_end"] + .8, word("with", M["desert"]) - .1, 60, 84), (5, word("with", M["desert"]) - .2, word("straight") + .2, 190, -100), (6, M["falls"] + .3, M["send"] + .1, 160, 70)]
def scene(t):
    lat, lon, dist, cy, tilt = path(CAM, t); cam = G.Cam(lat, lon, dist, 42, cy, tilt); cam.lon = lon; u = santa(t); hr = 25.5 if t < M["plan"] + .3 else hour(u) if t > M["start"] - .35 else 10 + 15.5 * (1 - ez(t, M["plan"] + .3, M["start"] - .3)); hr = 25.5 if T_MID + .3 < t < T_S else hr; hr = max(hr, 25.5) if t >= T_S else hr
    if T_MID < t <= T_MID + .3: hr = 24 + 1.5 * (t - T_MID) / .3
    storm = 1. if t > M["plan_end"] else .55; im = G.earth(t, cam, round(hr, 2), 1., storm, max(1 - ez(t, M["why"], M["why"] + 1), win(t, T_MID - 1.3, M["atlantic_end"], .8, .8), ez(t, M["send"], M["send"] + 1))); strokes(im, G.streaks(t, cam, round(hr, 2)), 3, .80)
    hook = 1 - ez(t, M["hook_end"] + .1, M["hook_end"] + .5)
    if hook > .01: strokes(im, [dashed(cam, 5, .95 * hook)], 0, solid=True); gust(im, cam, t, min(u + .10, 5.95), hook)
    # the route draws itself, then follows him
    d = ez(t, M["plan"] + .9, M["plan_end"] + .1) * 6 * (1 - ez(t, M["start"] - .5, M["start"]))
    if M["plan"] - .1 < t < M["start"]:
        q = 1 - ez(t, M["start"] - .5, M["start"]); e5 = ez(t, M["plan"] - .1, M["plan"] + 1.3); e0 = ez(t, M["plan"] + 1.5, M["plan_end"]); strokes(im, [dashed(cam, 5, .8 * q * ez(t, M["plan"] - .1, M["plan"] + .4))], 0, solid=True)
        for u0, u1 in ((5, 5 + .999 * e5), (0, 2 * e0)):
            if u1 - u0 > .01: p, v = curve(cam, "gold", u0, u1); strokes(im, [(p, v * q, 8, GOLD)], 10, solid=True)
    if t >= M["start"] - .1:
        k = int(u); full = ez(t, M["send"] - .2, M["send"] + 1.); g = [dashed(cam, j, .8 * (1 if j == k or full > .5 else .45)) for j in range(6) if j in (0, 1, 5) and (j <= k or full > 0)]
        if t > M["storms"] - .2 or full: strokes(im, g, 0, solid=True)
        p, v = curve(cam, "gold", 0, max(u, .01)); strokes(im, [(p, v, 8, GOLD)], 10, solid=True)
        if u < 5.98: p, v = curve(cam, "gold", u, min(k + 1, 5.999)); strokes(im, [(p, v * .55 * ez(t, M["start"], M["start"] + .5), 4, GOLD)], 0, solid=True)
    a = win(t, M["atlantic"] + .5, T_S + .3)
    if a > .01: gust(im, cam, t, 5.42, a)
    for i, t0, t1, dx, dy in LAB:
        a = win(t, t0, t1); s = STOPS[i]; x, y, v = cam.project(54.2 if i == 5 else s[1], -2.6 if i == 5 else s[2], .004)
        if a > .01 and v and -40 < x < W + 40:
            if i != 5: dot(im, x, y, 11, GOLD, a)
            w = max(font("Inter-Bold", 46).getlength(NAME[i]), font("Inter-Bold", 40).getlength(GM[i])) / 2 + 44; lx, ly = min(max(x + dx, w), W - w), y + dy; a *= 1 - G.S(ly, 1330, 1400); text(im, (lx, ly - 24), NAME[i], 46, PAPER, a, sh=1.); text(im, (lx, ly + 26), GM[i], 40, GOLD, a, sh=1.)
    a = win(t, word("straight") - .1, M["atlantic_end"] + .35)                          # the two winds, side by side on the map
    for kind, uu, s, c, b, dx, dy in (("direct", 5.52, LEGS[5]["sd"]["head_max"], ICEB, a, -40, -70), ("gold", 5.55, LEGS[5]["sg"]["head_max"], GOLD, a * ez(t, T_S + .9, T_S + 1.3), 60, 90)):
        x, y, v = cam.project(*leg(kind, uu), .016); an = "r" if dx < 0 else "l"; x = max(x, 380); text(im, (x + dx, y + dy), f"{s} mph", 70, c, b, an, sh=1.); text(im, (x + dx, y + dy + 56), "worst headwind", 34, PAPER, b, an, sh=1.)
    fl = (1 - win(t, M["plan"] - .1, M["start"] + .1, .3, .3)) * (1 - ez(t, M["send"] + .2, M["send"] + .9) * 0)
    if fl > .01:
        la, lo = leg("gold", u) if t > M["plan"] else leg("direct", u); x, y, v = cam.project(la, lo, .03); l2 = leg("gold" if t > M["plan"] else "direct", min(u + .03, 5.9999)) if u < 5.95 else leg("gold", 5.9999); l1 = leg("gold" if t > M["plan"] else "direct", max(u - .03, 0)); a_, b_ = cam.project(*l1, .03), cam.project(*l2, .03); dx, dy = b_[0] - a_[0], b_[1] - a_[1]; ang = math.degrees(math.atan2(-dy, max(-dx, 22))); ang = float(np.clip(ang * .6, -26, 26)); bob = 5 * math.sin(t * 3.1)
        if v: SL.draw(im, x, y - 14 + bob, 430 if t < M["why"] else 430 - 40 * ez(t, M["why"], M["why"] + 1.2), ang, fl, t)
    title(im, (("Britain, Santa's", PAPER), ("facing a 100 mph", ICEB), ("headwind tonight.", PAPER)), hook, size=102)
    a = win(t, M["why"] + .9, M["plan"] - .05); text(im, (W / 2, 318), "Santa flies west", 92, GOLD, a, face="Gloock-Regular"); a *= ez(t, word("jet") - .1, word("jet") + .3); text(im, (W / 2, 420), "The jet stream blows east", 76, ICEB, a, face="Gloock-Regular")
    title(im, (("Santa's smoothest route", PAPER), ("round tonight's wind", GOLD)), win(t, M["plan"] - .02, M["start"] + .0), y=310, size=84, step=100)
    a = win(t, word("swings") - .3, M["storms_end"] + .5); text(im, (W / 2, 318), "Thunderstorm risk", 88, ROSE, a, face="Gloock-Regular")
    a = win(t, T_D - .1, word("with", M["desert"]) - .1); text(im, (W / 2, 318), "Round the jet stream", 88, ICEB, a, face="Gloock-Regular"); a = win(t, word("with", M["desert"]) - .1, M["atlantic"] + .2, .2); text(im, (W / 2, 318), "Merry Christmas, Britain", 82, GOLD, a, face="Gloock-Regular")
    a = win(t, M["falls"] + .5, M["send"]); text(im, (W / 2, 318), "Angel Falls, Venezuela", 86, PAPER, a, face="Gloock-Regular")
    title(im, (("Send this to someone", PAPER), ("waiting up for him.", GOLD)), win(t, M["send"] - .05, 99, .25), y=306, size=96, step=110)
    a = win(t, M["why"] + .5, M["send"] - .1); text(im, (W / 2, 1610), "ECMWF forecast, 24 to 25 December: wind at about 34,000 ft", 25, PAPER, a * .8, sh=.7)
    return im
def frame(t): im = scene(t); caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
def one(t): cv2.setNumThreads(2); return cv2.resize(frame(float(t)), (540, 960), interpolation=cv2.INTER_AREA)
if __name__ == "__main__":
    if sys.argv[1] == "--one": Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=93)
    if sys.argv[1] == "--stills":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as ex: o = list(ex.map(one, sys.argv[3:]))
        n = 6; o += [np.zeros_like(o[0])] * (-len(o) % n) if len(o) > n else []; Image.fromarray(np.vstack([np.hstack(o[i:i + n]) for i in range(0, len(o), n)])).save(sys.argv[2], quality=90)
    if sys.argv[1] == "--part":
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; os.makedirs(sys.argv[4], exist_ok=True)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", f"{sys.argv[4]}/part_{i:02d}.mp4"], stdin=subprocess.PIPE)
        from multiprocessing import Pool
        cv2.setNumThreads(1); G.data(); G.met()
        with Pool(int(os.environ.get("POOL", 4))) as P:
            for k, im in enumerate(P.imap(frame, [k / FPS for k in range(a, b)])): p.stdin.write(im.tobytes()); print(a + k, flush=True)
        p.stdin.close(); assert p.wait() == 0
