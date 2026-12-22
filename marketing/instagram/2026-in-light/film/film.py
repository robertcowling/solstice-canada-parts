"""'2026 in light', narrated Reel in the riso inks. Pictures only. py film.py still 2 5 | py film.py chunk i n out.mp4"""
import os, sys, math, json, subprocess, datetime as dt
import numpy as np, cv2, imageio_ffmpeg
from PIL import Image, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../new-year-light")); sys.modules.pop("film", None)
import importlib.util as iu
_s = iu.spec_from_file_location("nyfilm", os.path.join(HERE, "../../new-year-light/film.py")); N = iu.module_from_spec(_s); _s.loader.exec_module(N)
from globe import A, smooth, GL, IR, IB, INK, CREAM, PINK, SUN
Lay, F, fade, tag = N.Lay, N.F, N.fade, N.tag
W, H, FPS, SS, V, DUR = 1080, 1920, 30, 1.5, .4, 51.0; w, h = int(W * SS), int(H * SS)
S = json.load(open(os.path.join(HERE, "series.json"))); MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(); D1 = dt.date(2026, 1, 1)
MS = [(dt.date(2026, m, 1) - D1).days for m in range(1, 13)]
YY, XX = np.mgrid[0:h, 0:w].astype(np.float32); XX /= SS; YY /= SS
def ez(t, a, b): return float(smooth(t, a, b))
def out3(t, a, b): x = min(1, max(0, (t - a) / (b - a))); return 1 - (1 - x) ** 3
_p = 8.4; _a = math.radians(15); _u, _v = XX * math.cos(_a) - YY * math.sin(_a), XX * math.sin(_a) + YY * math.cos(_a)
DOTR = np.hypot(_u % _p - _p / 2, _v % _p - _p / 2)                       # one fixed dot screen for every blue tint
def dots(c, b=np.s_[:]): return np.clip((_p * .56 * np.sqrt(np.clip(c, 0, 1)) - DOTR[b]) * SS + .5, 0, 1)
_g = cv2.resize(np.random.default_rng(3).normal(0, 1, (h // 2, w // 2)).astype(np.float32), (w, h))
class Ink:
    def __init__(s): s.y, s.p, s.b = (np.zeros((h, w), np.float32) for _ in range(3))
    def add(s, box, y=None, p=None, b=None):
        for k, a in (("y", y), ("p", p), ("b", b)):
            if a is not None: L = getattr(s, k)[box]; np.maximum(L, a, out=L)
    def image(s):
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; o = (A(252, 224, 231) * (1 - t) + A(254, 234, 216) * t) / 255
        for k, c, d in ((s.y, A(255, 206, 40), (-1, 2)), (s.p, A(255, 72, 150), (2, 1)), (s.b, A(42, 72, 158), (0, 0))):
            k = np.roll(k, d[::-1], (0, 1)); k[:, :3] = k[:, 3:4]; k[:, -3:] = k[:, -4:-3]
            o = o * (1 - np.clip(k * (1 + .07 * _g), 0, 1)[..., None] * (1 - c / 255))
        o *= 1 + .012 * _g[..., None]; return Image.fromarray((cv2.resize(o, (W, H), interpolation=cv2.INTER_AREA).clip(0, 1) * 255).astype(np.uint8)).convert("RGBA")
def box(cx, cy, r): return np.s_[max(0, int((cy - r) * SS)):max(0, min(h, int((cy + r) * SS))), max(0, int((cx - r) * SS)):max(0, min(w, int((cx + r) * SS)))]
def dial(I, cx, cy, R, name, rot=0, upto=365, al=1., focus=None):
    """A year as a ring: angle is the day, radius the clock; daylight glows between sunrise and sunset."""
    if al < .01 or R < 5: return
    b = box(cx, cy, R + 4); X, Y = XX[b] - cx, YY[b] - cy
    if not X.size: return
    r = np.hypot(X, Y); d = ((np.degrees(np.arctan2(X, -Y)) - rot) % 360) / 360 * 365; R0 = .25 * R; m = (r - R0) / (R - R0) * 1440
    rise, sets = (np.array(v + v[:1], np.float32) for v in S[name]); i = np.minimum(d.astype(int), 364); a, z = rise[i], sets[i]; px = 1440 / ((R - R0) * SS)
    ins = np.clip((r - R0) * SS + .5, 0, 1) * np.clip((R - r) * SS + .5, 0, 1) * np.clip((upto - d) * r / 58 * SS + .5, 0, 1) if upto < 365 else np.clip((r - R0) * SS + .5, 0, 1) * np.clip((R - r) * SS + .5, 0, 1)
    day = np.clip((m - a) / px + .5, 0, 1) * np.clip((z - m) / px + .5, 0, 1) * ins; f = np.clip((m - a) / (z - a), 0, 1); day = day * al
    dim = 1. if focus is None else .42 + .58 * np.exp(-(((d - focus + 182.5) % 365 - 182.5) / 13) ** 2)
    I.add(b, y=day * (.10 + .62 * f ** 1.5) * dim, p=day * (.40 + .22 * (1 - f) ** 2) * dim, b=dots(.42 * ins * al, b) * (ins * al - day).clip(0, 1) * .72)
def spot(cx, cy, r, deg): a = math.radians(deg); return cx + r * math.sin(a), cy - r * math.cos(a)
def months(L, cx, cy, R, rot):
    for k, d in enumerate(MS): x, y = spot(cx, cy, R + 36, (d + 15) / 365 * 360 + rot); L.text((x, y), MON[k], IR, 30)
def hm(m): m = int(round(m)); return f"{m // 60}h {m % 60:02d}m"
def heads(im, t, a, b, rows, z):
    al = fade(t, a, b, .4, .3)
    if al > 0:
        L = Lay()
        for i, s in enumerate(rows): L.text((540, 296 + i * z * .98), s, GL, z)
        L.put(im, al)
CAPS = [(0, "Shetland got more daylight than Cornwall this year."), (4.3, "Forty-six hours more."), (6.7, "Yes, Shetland."), (8.2, "Where the shortest day is under six hours long."), (12.3, "But its summer days are so long,"), (14.2, "they more than pay it back."),
        (17.0, "This is London's whole year, drawn in light."), (21.0, "Every line is one day, from sunrise to sunset."), (25.2, "On sixty evenings, the sun set after nine o'clock."), (29.45, "How many do you remember?"), (31.4, "And the light is already on its way back."),
        (34.75, "2027 begins with seven hours"), (37.0, "and fifty-six minutes of it."), (39.5, "By the end of January, more than nine."), (42.4, None)]
END = 42.75; pt = lambda x, y: (lambda lo, la: (x, y, 1.))
def frame(t):
    I = Ink(); u = ez(t, 6.5, 7.9)                                         # Lerwick comes forward, Penzance leaves
    if t < 17.3:
        sw = 365 * (.35 + .65 * out3(t, 0, 1.1)); g = 1 + .02 * math.sin(t * 1.1); cx, cy, R = 285 + 255 * u, 880 + 95 * u, (232 + 188 * u) * (g if u == 0 else 1)
        rot = -172 / 365 * 360 * ez(t, 11.9, 13.7); fo = 354 if 8.4 < t < 12.3 else 171 if t > 13.2 else None
        q = 1 - ez(t, 16.7, 17.2); dial(I, cx, cy, R * (.9 + .1 * q), "Lerwick", rot, sw, q, fo); dial(I, 795 + 560 * u, 880, 232, "Penzance", 0, sw)
        im = I.image()
        if t < 7: 
            al = 1 - ez(t, 6.4, 6.8); L = Lay()
            for x in (285, 795): L.d.ellipse((x - 232, 648, x + 232, 1112), outline=INK + (150,), width=2)
            for x, n, tot in ((285, "Lerwick", 4522), (795, "Penzance", 4476)): L.text((x, 1168), n, GL, 62); L.text((x, 1232), f"{int(tot * (.35 + .65 * out3(t, 0, 1.1))):,} hours", IB, 38)
            L.put(im, al); k = out3(t, 4.5, 5.3)
            if k > 0: L = Lay(); z = int(150 * (.8 + .2 * k)); s = f"{round(46 * k)} hours"; ws = F(GL, z).getlength(s); wp = F(IB, int(z * .8)).getlength("+"); x0 = 540 - (ws + wp + 10) / 2; L.text((x0, 1398), "+", IB, int(z * .8), a="lm"); L.text((x0 + wp + 10, 1392), s, GL, z, a="lm"); L.put(im, al * min(1, k * 2))
        else:
            L = Lay(); months(L, cx, cy, R, rot); L.text((cx, cy), "Lerwick", GL, 44); L.put(im, ez(t, 7.5, 8.1) * q)
            x, y = spot(cx, cy, .25 * R + .75 * R * .535, 354 / 365 * 360); tag(im, pt(x, y), (0, 0), (cx - x, cy - y), "21 December", "5h 49m of daylight", fade(t, 8.7, 12.0))
            x, y = spot(cx, cy, .25 * R + .75 * R * .56, 0); tag(im, pt(x, y), (0, 0), (cx - x, cy - y), "21 June", "18h 55m of daylight", fade(t, 13.6, 17.0))
        heads(im, t, -1, 6.7, ["Shetland got", "more daylight", "than Cornwall"], 116); heads(im, t, 7.2, 12.2, ["Shortest day:", "under six hours"], 124); heads(im, t, 12.5, 17.1, ["Longest day:", "nearly nineteen"], 124)
    elif t < 25.6:
        upto = 365 * ez(t, 17.6, 24.3) if t < 24.3 else 365; q = ez(t, 17.3, 17.7) * (1 - ez(t, 25.2, 25.6)); cx, cy, R = 540, 975, 425
        dial(I, cx, cy, R, "London", 0, upto, q); im = I.image(); L = Lay(); months(L, cx, cy, R, 0); L.d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=INK, width=2)
        i = min(364, int(upto)); d = D1 + dt.timedelta(i)
        if upto < 365:
            a = upto / 365 * 360; L.d.line([spot(cx, cy, .25 * R, a), spot(cx, cy, R + 8, a)], fill=INK, width=6); r_, s_ = S["London"][0][i], S["London"][1][i]; m = .25 * R + .75 * R * s_ / 1440; x, y = spot(cx, cy, m, a); L.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=SUN, outline=CREAM, width=4)
            L.text((cx, cy - 22), f"{d.day} {MON[d.month - 1]}", IB, 36); L.text((cx, cy + 26), hm(S["London_dl"][i]), GL, 44)
        else: L.text((cx, cy), "London", GL, 46)
        L.put(im, q); heads(im, t, 17.3, 25.4, ["London's year,", "drawn in light"], 128)
    elif t < 31.9:
        q = ez(t, 25.6, 25.9) * (1 - ez(t, 31.5, 31.9)); n = 0
        for k in range(60):
            c, r = k % 6, k // 6; x, y = 540 + (c - 2.5) * 148, 588 + r * 92; f = out3(t, 25.9 + k * .042, 26.6 + k * .042)
            if t < 25.9 + k * .042: continue
            n = k + 1; hi = math.sin(math.pi * (k + .5) / 60); by = y - 46 + 38 * f + 5 * math.sin(2.4 * t - .5 * c - .4 * r) * ez(t, 28.9, 29.6); b = box(x, y - 14, 62); X, Y = XX[b] - x, YY[b]
            disc = np.clip((41 - np.hypot(X, Y - by)) * SS + .5, 0, 1) * np.clip((y + 12 - Y) * SS + .5, 0, 1) * q; v = np.clip((Y - by + 41) / 82, 0, 1); I.add(b, y=disc * (.75 - .25 * v + .2 * hi), p=disc * (.30 + .5 * v))
        im = I.image(); L = Lay()
        for r in range(10): L.d.line([(110, 600 + r * 92), (970, 600 + r * 92)], fill=INK + (110,), width=2)
        L.put(im, q); heads(im, t, 25.6, 31.7, [f"{n} sunsets", "after nine o'clock"], 118)
    elif t < END + 1:
        q = ez(t, 31.8, 32.3); u = ez(t, 38.5, 41.6); hz = 1290; sy = 1330 - 110 * ez(t, 32, 35) - 330 * u; sx = 540
        X, Y = XX - sx, YY - sy; r = np.hypot(X, Y); up = np.clip((hz - YY) * SS + .5, 0, 1); disc = np.clip((300 - r) * SS + .5, 0, 1) * up * q; v = np.clip((Y + 300) / 600, 0, 1)
        glow = np.exp(-np.clip(r - 300, 0, None) / 210) * up * q * (.5 + .5 * u); I.y = np.maximum(disc * (.85 - .3 * v), glow * .42 * (1 - disc)); I.p = np.maximum(disc * (.30 + .38 * v), glow * .30 * (1 - disc))
        sky = np.clip(.55 - .30 * u - glow * .8, 0, 1) * smooth(YY, 500, 800) * up; I.b = dots(sky) * (sky > .004) * (1 - disc) * .55 * q
        dn = 1 - up; dep = YY - hz; wave = np.sin(dep * .36 + 5 * np.sqrt(np.clip(dep, 0, None)) - t * 2.6 + 1.1 * np.sin(XX * .019 + t * .9 + dep * .05)); ref = np.exp(-(X / (150 + dep * .9 + 60 * wave)) ** 2) * dn * q * np.clip(1 - dep / 330, 0, 1)
        lit = np.clip(ref * 1.5 * (wave > -.15), 0, 1); I.y = np.maximum(I.y, lit * .62); I.p = np.maximum(I.p, lit * .42); I.b = np.maximum(I.b, dots(.5 * dn * np.clip(1 - dep / 330, 0, 1)) * (1 - lit) * dn * (dep < 330) * .6 * q)
        im = I.image(); j = min(30, int(u * 30.99)); L = Lay()
        L.text((540, sy - 50 if sy < 1180 else 1130), hm(S["Jan"][j]), GL, 128, CREAM if False else INK); L.text((540, sy + 42 if sy < 1180 else 1222), f"{j + 1} January 2027", IB, 40); L.put(im, ez(t, 34.9, 35.4) * (1 - ez(t, END, END + .5)))
        heads(im, t, 31.9, END + .3, ["The light is", "coming back"], 140)
    else: im = N.cached("cta", N.ctabg).copy()
    N.cta(im, t + 55.7 - END); L = Lay(); L.text((540, 190), "warmsector.com", IB, 30); L.put(im, 1 - ez(t, END, END + .5))
    for (a, s), (b, _) in zip(CAPS, CAPS[1:]):
        if s and (a + V - .08 if a else 0) <= t < b + V - .08: z = 36 if len(s) > 48 else 40; x = F(IB, z).getlength(s); L = Lay(); L.pill((540 - x / 2 - 30, 1528, 540 + x / 2 + 30, 1608), 30); L.text((540, 1568), s, IB, z); L.put(im, ez(t, a + V - .1, a + V + .06) if a else 1)
    return np.asarray(im.convert("RGB"))
if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "still":
        os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
        for s in sys.argv[2:]: Image.fromarray(frame(float(s))).save(os.path.join(HERE, "data", f"t{float(s):05.1f}.jpg"), quality=92)
    else:
        from multiprocessing import Pool
        i, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; C = int(END * FPS); fr = range(C * i // n, C * (i + 1) // n) if i < n else range(C, int(DUR * FPS))
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "19", "-maxrate", "6M", "-bufsize", "12M", "-preset", "slow", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        with Pool(4) as pool:
            for f in pool.imap(frame, [k / FPS for k in fr]): p.stdin.write(f.tobytes())
        p.stdin.close(); sys.exit(p.wait())
