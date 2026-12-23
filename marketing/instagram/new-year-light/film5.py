"""'New Year, twice': one slow turn of the pastel globe with midnight, then the hop from Samoa over the date line. py film5.py still 2 20 | plan | chunk i n out.mp4"""
import sys, os, math, json
if __name__ == "__main__": sys.modules["film5"] = sys.modules["__main__"]
import numpy as np, cv2
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter1d
import film as N, film2 as M, earth2 as E2, fire
from film import Lay, F, fade, tag, track, GL, IR, IB, INK, CREAM, PINK, SUN, smooth, HERE
from places import P, gmt
W, H, FPS = 1080, 1920, 30
E2.ZGOLD = (255, 214, 170)
fire.AMBER = fire.C(255, 186, 104); fire.PAL = [(fire.CREAM, fire.ROSE), (fire.GOLD, fire.ROSE), (fire.LILAC, fire.CREAM), (fire.CREAM, fire.LILAC), (fire.CREAM, fire.ROSE), (fire.LILAC, fire.ROSE)]      # two clear colours in every shell, never plain orange
fire.KIND = ["peony", "chrys", "peony", "ring", "chrys", "peony", "chrys"]
M.fireworks = fire.fireworks; M.show = lambda x, y, t, t0, seed, rad, n=5, gap=.4, spread=1.: fire.show(x, y, t, 63.5 if t0 > 60 else t0, seed, rad, 7 if t0 > 60 else 4, .36, spread)      # the second party starts as American Samoa strikes midnight
_ck = M.clock; M.clock = lambda o: _ck(min(o, 64.25))            # film2's clock runs back to a sunrise after this; here it stops at the second midnight
_f = N.fade; M.fade = lambda t, p, q, i=.35, o=.35: _f(t, p, 90 if 64 < q < 65 else q, i, o)                    # the Samoa cards stay up until the print
K = json.load(open(os.path.join(HERE, "voice/v5/marks.json"))); a = lambda n, d=0.: K[n][0] + d; z = lambda n, d=0.: K[n][1] + d
OFF = K["twice"][0] - K["twice"][2] - .5                       # film2's clock for the Samoa scene = this film's time - OFF
SAM, END, DUR = a("twice", .9), K["print"][0] - .3, K["dur"]
clock = track([(0, 9.93), (.9, 10.0), (z("kir"), 10.12), (a("west", .6), 10.5), (z("west", .3), 11.0), (z("west", 1.5), 13.0), (z("west", 2.6), 14.0), (a("jap", .5), 15.0), (z("jap", .5), 16.2), (a("ind", .5), 18.5), (z("ind", .4), 19.7), (z("ind", 2.0), 21.2), (a("spa", .1), 23.0),
               (z("spa", .4), 23.4), (z("uk", -.15), 24.0), (z("uk", 1.6), 25.6), (a("nyc", .2), 29.0), (z("nyc", 1.4), 31.7), (a("last", 2.0), 35.0), (SAM + 1, 35.05), (DUR, 35.1)])
_g = np.arange(-6, DUR + 6, 1 / 30)
def glide(keys, s): q = track([(-6, keys[0][1])] + keys + [(DUR + 6, keys[-1][1])]); v = gaussian_filter1d(np.array([q(x) for x in _g]), s * 30); return lambda t: float(np.interp(t, _g, v))
lon_ = glide([(0, 203), (z("kir"), 193), (z("west"), 176), (z("west", 2.4), 150), (a("jap", 2.2), 124), (a("ind", 2.2), 76), (z("ind", 1.8), 36), (a("spa", 1.8), 4), (z("uk", .3), -15), (z("nyc", -.4), -70), (a("last", 2.6), -135), (SAM - 1.4, -168), (SAM + 1.5, -172)], 1.5)
lat_ = glide([(0, 0), (z("kir"), -2), (z("west", 2.2), -12), (a("jap", 2.2), 18), (a("ind", 2.2), 14), (z("ind", 1.8), 6), (a("spa", 1.8), 30), (z("uk", .5), 36), (z("nyc"), 24), (a("last", 3.0), 2), (SAM + 1, -6)], 1.8)
rad_ = glide([(0, 452), (z('kir'), 462), (z('west', 1), 496), (DUR, 496)], 1.5)
def zones(t):
    def f(mid):
        T0 = N.cached("reach", lambda: np.array([reach(min(m, 35.0)) if m >= 10 else 999. for m in mid])); q = t - T0; on = np.clip(q / 1.1, 0, 1); on = on * on * (3 - 2 * on); return on, np.where(q > 0, np.clip(q / .3, 0, 1) * np.exp(-np.clip(q, 0, None) / .9) * .6, 0), 1.
    return f
def reach(h): return next((x for x in np.arange(0, SAM + 1, 1 / 60) if clock(x) >= h - 1e-3), 999.)
def proj(t, lo, la):
    R0 = rad_(t); p, A_, b = math.radians(lat_(t)), math.radians(la), math.radians(lo - lon_(t)); q = math.sin(p) * math.sin(A_) + math.cos(p) * math.cos(A_) * math.cos(b)
    return W / 2 + R0 * math.cos(A_) * math.sin(b), 1000 - R0 * (math.cos(p) * math.sin(A_) - math.sin(p) * math.cos(A_) * math.cos(b)), q
SKIP = {"Auckland", "Fiji", "Lagos", "Cairo", "Karachi", "Bangkok", "Buenos Aires", "Newfoundland", "Denver", "Mexico City", "Reykjavik", "Lima"}     # these still light up; fewer labels keeps it calm
def plan():
    L, lim = [], SAM + .4
    for n, la, lo, zz, v in P + [("Madrid", 40.4, -3.7, "Europe/Madrid", 1)]:
        if n in SKIP or n == "Paris": continue
        t0 = reach(gmt(zz)); A_, b, sa, sb = M.label(n, gmt(zz), 1); w = (max(F(IB, sa).getlength(A_), F(IR, sb).getlength(b)) + 36, 88)
        ts = np.arange(t0, min(t0 + (9 if n == 'American Samoa' else 4.0), lim), .1); vis = [x for x in ts if proj(x, lo, la)[2] > .25]; L.append(dict(n=n, la=la, lo=lo, v=v, t0=t0, t1=vis[-1] if vis else t0 + 1, a=A_, b=b, w=w))
    done = []
    for q in sorted(L, key=lambda q: (-q["v"], q["t0"])):
        best = None
        for dx, dy in [(s * (q["w"][0] / 2 + k), j) for k in (26, 60, 110) for s in (1, -1) for j in (0, 60, 120, 180, -60, -120)] + [(0, j) for j in (84, 130, 190, -84, -130)]:
            c = (abs(dx) + abs(dy)) * .02
            for x in np.arange(q["t0"], q["t1"], .2):
                X, Y, _ = proj(x, q["lo"], q["la"]); cx, cy = X + dx, Y + dy; c += 3 * max(0, q["w"][0] / 2 + 14 - cx, cx + q["w"][0] / 2 + 14 - W) / 10 + 4 * max(0, 545 - cy + q["w"][1] / 2, cy + q["w"][1] / 2 - 1500) / 10
                for o in done:
                    if o["t0"] - .1 <= x <= o["t1"] + .3:
                        OX, OY, _ = proj(x, o["lo"], o["la"]); px, py = OX + o["off"][0], OY + o["off"][1]; ox, oy = (q["w"][0] + o["w"][0]) / 2 + 8 - abs(cx - px), (q["w"][1] + o["w"][1]) / 2 + 8 - abs(cy - py)
                        if ox > 0 and oy > 0: c += 4 + min(ox, oy) * .2
                        if abs(OX - cx) < q["w"][0] / 2 + 8 and abs(OY - cy) < q["w"][1] / 2 + 12: c += 6
                        if abs(X - px) < o["w"][0] / 2 + 8 and abs(Y - py) < o["w"][1] / 2 + 12: c += 6
            if best is None or c < best[0]: best = (c, dx, dy)
        q["off"] = best[1:]; q["cost"] = best[0]
        if q["v"] or best[0] < 14: done.append(q)
    return sorted(done, key=lambda q: q["t0"])
def glint(im, pts):
    """A place arriving: a soft warm glow that swells and settles. No smears, no sparks."""
    b = np.zeros((H // 4, W // 4), np.float32)
    for x, y, q in pts:
        if 0 < q < 3.2: g = min(q / .35, 1) * math.exp(-max(q - .35, 0) / 1.0); s = 9 + 10 * min(q, 1.5); X, Y = np.meshgrid(np.arange(W // 4) - x / 4, np.arange(H // 4) - y / 4); b += g * np.exp(-(X ** 2 + Y ** 2) / (2 * s * s))
    if b.max() < .004: return im
    m = np.clip(cv2.resize(b, (W, H)), 0, 1)[..., None] * .72; q = np.asarray(im.convert("RGB"), np.float32); return Image.fromarray((q * (1 - m) + np.array((255, 246, 222), np.float32) * m).astype(np.uint8)).convert("RGBA")
def globe(t):
    R0 = rad_(t); im, xy = E2.earth(t, lon_(t), lat_(t), R0, clock(t), zones=zones(t)); al = fade(t, a("west", -.2), SAM + 2, .8, .5); lo = (24 - clock(t)) * 15
    if al > 0:                                                                                              # the midnight line
        L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
        for p, q in zip(pts, pts[1:]):
            if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 246, 226, 235), width=6)
        g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.6))); L.im = g; L.put(im, al)
    Q = N.cached("plan", plan); im = glint(im, [xy(q["lo"], q["la"])[:2] + (t - q["t0"],) for q in Q if xy(q["lo"], q["la"])[2] > .2]); sh = []
    x, y, _ = xy(-157.4, 1.9); sh += fire.show(x - 10, y - 40, t, .15, 4, 200, 8, .55, .95) + fire.show(x - 10, y - 40, t, z("kir", -1.0), 9, 180, 4, .45, .8)      # only a few displays, big, and over dark sea
    for lo, la, dx, dy, t0, sd, r_, n in ((151.2, -33.9, 190, -30, z("west", 1.6), 12, 135, 3), (-.13, 51.5, -300, 350, z("uk", -.1), 9, 165, 4)): x, y, q = xy(lo, la); sh += fire.show(x + dx, y + dy, t, t0, sd, r_, n, .45, .55 if n == 4 else .8) if q > .2 else []
    def inside(q):                                                                                          # every burst stays wholly on the globe
        X, Y, A, S, r_, kd = q; d = math.hypot(X - 540, Y - 1000); m = R0 - r_ * 1.12; k = min(1, m / max(d, 1)); return 540 + (X - 540) * k, 1000 + (Y - 1000) * k, A, S, r_, kd
    was = np.asarray(im.convert("RGB"), np.float32); im = fire.fireworks(im, [inside(q) for q in sh], (540, 1000, R0))
    if sh: Y, X = np.mgrid[0:H, 0:W].astype(np.float32); k = np.clip((R0 - np.hypot(X - 540, Y - 1000)) / 10, 0, 1)[..., None]; im = Image.fromarray((was * (1 - k) + np.asarray(im.convert("RGB"), np.float32) * k).astype(np.uint8)).convert("RGBA")
    al = {q["n"]: fade(t, q["t0"], q["t1"] + .3, .35, .45) for q in Q}; L = Lay()
    for q in Q:
        x, y, _ = xy(q["lo"], q["la"])
        if al[q["n"]] > .01: L.d.line([(x, y), (x + q["off"][0], y + q["off"][1])], fill=CREAM + (int(255 * al[q["n"]]),), width=3)
    L.put(im, 1)
    for q in Q:
        if al[q["n"]] < .01: continue
        x, y, _ = xy(q["lo"], q["la"]); L = Lay(); cx, cy = x + q["off"][0], y + q["off"][1]; w, h = q["w"]; L.pill((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 20, CREAM); L.text((cx, cy - 18), q["a"], IB, 34); L.text((cx, cy + 20), q["b"], IR, 28); L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=PINK, outline=CREAM, width=3); L.put(im, al[q["n"]])
    tag(im, xy, (-157.4, 1.9), (-150, 250), "Kiritimati, Kiribati", "midnight (10:00 GMT)", fade(t, a("kir", 1.9), a("west", .9)))
    k = fade(t, a("west", .2), SAM + .15, .5, .5)
    if k > 0:
        h = clock(t); m = int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; L = Lay(); x = 278
        for ch in s: w = 50 if ch == ":" else 98; L.text((x + w / 2, 300), ch, GL, 168); x += w
        L.text((x + 22, 330), "GMT", IB, 50, a="lm"); L.text((540, 430), "New Year's Eve" if m < 1440 else "1 January 2027", IB, 44, (214, 40, 108) if m >= 1440 else INK); L.put(im, k)
    L = Lay(); [L.text((540, 277 + i * 128), s, GL, 138) for i, s in enumerate(["2027 starts", "at 10am"])]; L.text((540, 494), "on New Year's Eve, UK time", IB, 40); L.put(im, fade(t, -1, a("west", .1), .3, .4)); return im
def samoa(t):
    o = t - OFF; im, xy = E2.earth(t, -171.55 + .05 * smooth(t, SAM - 1, END + 1), -13.80, 16800 * (1 + .08 * (t - SAM) / (END - SAM)), M.clock(max(o, 46.0)), fine=(("samoa_z9", 700),)); im = M.samoa(im, xy, o)       # hardly moves
    for a_, b_, rows, zz in M.TITLES:
        if a_ > 41 and b_ < 65:
            k = fade(o, a_ if a_ > 42 else SAM + .7 - OFF, b_ if b_ < 64 else 90, .4, .3); L = Lay(); [L.text((540, 296 + i * zz * .98), s, GL, zz) for i, s in enumerate(rows)]; L.put(im, k)
    return im
CAPS = [(a("open"), "This New Year's Eve,"), (a("open", 1.35), "2027 starts at ten in the morning."), (a("kir", -.05), "You'll still be in your pyjamas."), (a("kir", 1.75), "But on Kiritimati,"), (a("kir", 3.15), "a speck of coral in the Pacific,"), (a("kir", 5.2), "it's midnight."), (z("kir", .5), None),
        (a("west"), "Now midnight heads west."), (z("west", .5), None), (a("jap"), "In Japan, temple bells ring 108 times."), (z("jap", .4), None),
        (a("ind"), "Then India."), (a("ind", 1.4), "More than a billion people."), (a("ind", 3.3), "One midnight."), (z("ind", .4), None), (a("spa"), "Spain is cramming in twelve grapes."), (z("spa", .3), None), (a("uk"), "And then, at last,"), (a("uk", 1.35), "it's us."), (z("uk", 1.0), None),
        (a("nyc"), "New York has five hours to wait."), (z("nyc", .5), None), (a("last"), "And the very last people?"), (a("last", 1.95), "American Samoa."), (a("last", 3.45), "Twenty-five hours after the first."), (z("last", .4), None)] + [(q + .5 + OFF, s) for q, s in M.CAPS if 40 < q < 64] + [(END - .1, None)]
CTA = lambda t: t + 55.7 - END
def frame(t):
    if t > END + .95: im = N.cached("cta", N.ctabg).copy()
    elif t < SAM: im = globe(t)
    elif t > SAM + 1.2: im = samoa(t)
    else: im = Image.blend(globe(t).convert("RGB"), samoa(t).convert("RGB"), float(smooth(t, SAM, SAM + 1.2))).convert("RGBA")
    N.cta(im, CTA(t)); L = Lay(); L.text((W / 2, 190), "warmsector.com", IB, 30); L.put(im, 1 - float(smooth(t, END, END + .5)))
    for (p, s), (q, _) in zip(CAPS, CAPS[1:]):
        if s and p - .08 <= t < q - .08: zz = 40; x = F(IB, zz).getlength(s); zz = 36 if x > 900 else 40; x = F(IB, zz).getlength(s); L = Lay(); L.pill((540 - x / 2 - 30, 1528, 540 + x / 2 + 30, 1608), 30); L.text((540, 1568), s, IB, zz); L.put(im, 1 if p < .5 else float(smooth(t, p - .1, p + .06)))
    return np.asarray(im.convert("RGB"))
if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for q in plan(): print(f"{q['n']:15} {q['t0']:.1f} to {q['t1']:.1f} cost {q['cost']:.1f}")
        v = np.diff([lon_(x) for x in np.arange(0, SAM, .1)]) * 10; k = np.argsort(v)[:1]; print("fastest turn", round(float(v.min()), 1), "deg/s at", k * .1, "| film", DUR, "Samoa", SAM, "print", END)
    else: M.main(frame, HERE, END, DUR)
