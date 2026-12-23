"""'2027 starts at 10am': a day spins past over Europe, the globe turns to Kiritimati, then goes round slowly with midnight. py film6.py still 2 20 | plan | chunk i n out.mp4"""
import sys, os, math, json
if __name__ == "__main__": sys.modules["film6"] = sys.modules["__main__"]
import numpy as np, cv2
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter1d
import film as N, film2 as M, earth2 as E2, fire
from film import Lay, F, fade, tag, track, GL, IR, IB, INK, CREAM, PINK, SUN, smooth, HERE
from places import P, gmt
W, H, FPS = 1080, 1920, 30
E2.ZGOLD = (255, 220, 168); E2.ZSEA = (255, 152, 172); E2.ZLAND, E2.ZWAT, E2.ZDAY, E2.ZLINE = .92, .78, .30, .34      # zones that have had midnight glow warm; the rest stay blue
fire.AMBER = fire.C(255, 186, 104); fire.PAL = [(fire.CREAM, fire.ROSE), (fire.GOLD, fire.ROSE), (fire.LILAC, fire.CREAM), (fire.CREAM, fire.LILAC), (fire.CREAM, fire.ROSE), (fire.LILAC, fire.ROSE)]      # two clear colours in every shell, never plain orange
fire.KIND = ["peony", "chrys", "peony", "ring", "chrys", "peony", "chrys"]
K = json.load(open(os.path.join(HERE, "voice/v6/marks.json"))); a = lambda n, d=0.: K[n][0] + d; z = lambda n, d=0.: K[n][1] + d
END, DUR = K["print"][0] - .5, K["dur"]; SAM = END + 2                       # SAM: past the end, so the globe runs right up to the print
v = lambda n, q: K[n][0] + q - K[n][2]                                       # film time of a word at q seconds in the take
clock = track([(0, -15.0), (.5, -10.5), (1.6, 3.2), (2.5, 9.1), (3.4, 9.93), (v("kir", 6.3), 10.0), (a("west"), 10.15), (20.4, 11.0), (22.8, 13.0), (v("jap", 17.4) + .7, 15.0), (v("chi", 25.5), 15.7), (v("chi", 27.78), 16.0), (v("nep", 29.8), 18.25), (v("nep", 32.3), 18.5), (44.0, 20.0), (45.1, 21.0), (46.3, 22.0), (v("aus", 36.25), 23.0),
               (v("lon", 40.1), 23.85), (v("lon", 40.9), 24.0), (64.4, 27.0), (v("nyc", 50.75), 29.0), (70.6, 30.0), (72.6, 32.0), (73.7, 33.0), (75.3, 34.0), (v("last", 56.1), 35.0), (DUR, 35.0)])
_g = np.arange(-6, DUR + 6, 1 / 30)
def glide(keys, s): q = track([(-6, keys[0][1])] + keys + [(DUR + 6, keys[-1][1])]); v = gaussian_filter1d(np.array([q(x) for x in _g]), s * 30); return lambda t: float(np.interp(t, _g, v))
lon_ = glide([(0, 355), (4.6, 351), (7.6, 275), (10.4, 203), (17, 195), (20.4, 180), (24.6, 153), (31, 124), (37, 98), (43, 70), (47, 42), (51, 17), (55.4, 5), (60, -11), (66.5, -58), (70, -80), (75, -118), (80, -158), (DUR, -176)], .8)      # opening turn, then about 4 to 8 degrees a second
lat_ = glide([(0, 34), (4.8, 33), (10.4, -2), (17, -5), (22, -10), (26, 14), (32, 24), (43, 20), (49, 34), (58, 38), (66, 26), (72, 24), (79, 2), (DUR, -4)], 1.4)
rad_ = glide([(0, 470), (10, 470), (20, 496), (DUR, 496)], 1.2)
def zones(t):
    def f(mid):
        T0 = N.cached("reach", lambda: np.array([reach(min(m, 35.0)) if m >= 10 else 999. for m in mid])); q = t - T0; on = np.clip(q / 1.1, 0, 1); on = on * on * (3 - 2 * on); return on, np.where(q > 0, np.clip(q / .3, 0, 1) * np.exp(-np.clip(q, 0, None) / .9) * .6, 0), 1.
    return f
def reach(h): return next((x for x in np.arange(0, END, 1 / 60) if clock(x) >= h - 1e-3), 999.)
def proj(t, lo, la):
    R0 = rad_(t); p, A_, b = math.radians(lat_(t)), math.radians(la), math.radians(lo - lon_(t)); q = math.sin(p) * math.sin(A_) + math.cos(p) * math.cos(A_) * math.cos(b)
    return W / 2 + R0 * math.cos(A_) * math.sin(b), 1000 - R0 * (math.cos(p) * math.sin(A_) - math.sin(p) * math.cos(A_) * math.cos(b)), q
SKIP = {"Auckland", "Fiji", "Karachi", "Bangkok", "Newfoundland", "Denver", "Reykjavik", "Lima", "Paris", "Brisbane", "Lagos", "Buenos Aires"}     # these still light up; fewer labels keeps it calm
def plan():
    L, lim = [], END
    for n, la, lo, zz, v in P + [("Kathmandu", 27.7, 85.3, "Asia/Kathmandu", 1), ("Vienna", 48.2, 16.4, "Europe/Vienna", 1)]:
        if n in SKIP: continue
        t0 = reach(gmt(zz)); A_, b, sa, sb = M.label(n, gmt(zz), 1); w = (max(F(IB, sa).getlength(A_), F(IR, sb).getlength(b)) + 36, 88)
        ts = np.arange(t0, min(t0 + (9 if n == 'American Samoa' else 4.6), lim), .1); vis = [x for x in ts if proj(x, lo, la)[2] > .25]; L.append(dict(n=n, la=la, lo=lo, v=v, t0=t0, t1=vis[-1] if vis else t0 + 1, a=A_, b=b, w=w))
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
    R0 = rad_(t); im, xy = E2.earth(t, lon_(t), lat_(t), R0, clock(t), zones=zones(t)); al = fade(t, a("west", -.4), SAM + 2, .8, .5); lo = (24 - clock(t)) * 15
    if al > 0:                                                                                              # the midnight line
        L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
        for p, q in zip(pts, pts[1:]):
            if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 246, 226, 235), width=6)
        g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.6))); L.im = g; L.put(im, al)
    Q = N.cached("plan", plan); im = glint(im, [xy(q["lo"], q["la"])[:2] + (t - q["t0"],) for q in Q if xy(q["lo"], q["la"])[2] > .2]); sh = []
    for lo, la, dx, dy, t0, sd, r_, n in ((-157.4, 1.9, -10, -40, v("kir", 8.3), 9, 185, 5), (151.2, -33.9, 190, -30, 23.1, 12, 135, 3), (-.13, 51.5, -300, 350, v("lon", 41.0), 9, 170, 5)): x, y, q = xy(lo, la); sh += fire.show(x + dx, y + dy, t, t0, sd, r_, n, .45, .55 if n == 5 and la > 9 else .8) if q > .2 else []      # three displays, over dark sea
    def inside(q):                                                                                          # every burst stays wholly on the globe
        X, Y, A, S, r_, kd = q; d = math.hypot(X - 540, Y - 1000); m = R0 - r_ * 1.12; k = min(1, m / max(d, 1)); return 540 + (X - 540) * k, 1000 + (Y - 1000) * k, A, S, r_, kd
    was = np.asarray(im.convert("RGB"), np.float32); im = fire.fireworks(im, [inside(q) for q in sh], (540, 1000, R0))
    if sh: Y, X = np.mgrid[0:H, 0:W].astype(np.float32); k = np.clip((R0 - np.hypot(X - 540, Y - 1000)) / 10, 0, 1)[..., None]; im = Image.fromarray((was * (1 - k) + np.asarray(im.convert("RGB"), np.float32) * k).astype(np.uint8)).convert("RGBA")
    al = {q["n"]: fade(t, q["t0"], q["t1"] + .3, .35, .45) for q in Q}; L = Lay()
    for q in Q:
        x, y, _ = xy(q["lo"], q["la"])
        if al[q["n"]] > .01: L.d.line([(x, y), (x + q["off"][0], y + q["off"][1])], fill=CREAM + (int(255 * al[q["n"]]),), width=3)
    for i, (lo, la) in enumerate(((77, 38.6), (90, 34.5), (105, 31.5), (117.5, 30.5), (130, 46.8))):         # China's five natural zones, counted, until it lights as one
        k = fade(t, v("chi", 25.3) + i * .22, v("chi", 27.75), .25, .3)
        if k > .01: x, y, _ = xy(lo, la); N_ = Lay(); N_.d.ellipse((x - 33, y - 33, x + 33, y + 33), fill=(214, 40, 108), outline=CREAM, width=4); N_.text((x, y), str(i + 1), IB, 40, CREAM); N_.put(im, k)
    L.put(im, 1)
    for q in Q:
        if al[q["n"]] < .01: continue
        x, y, _ = xy(q["lo"], q["la"]); L = Lay(); cx, cy = x + q["off"][0], y + q["off"][1]; w, h = q["w"]; L.pill((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 20, CREAM); L.text((cx, cy - 18), q["a"], IB, 34); L.text((cx, cy + 20), q["b"], IR, 28); L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=PINK, outline=CREAM, width=3); L.put(im, al[q["n"]])
    tag(im, xy, (-157.4, 1.9), (-150, 250), "Kiritimati, Kiribati", "midnight (10:00 GMT)", fade(t, v("kir", 8.0), a("west", 1.2)))
    k = fade(t, a("west", .2), END + .1, .5, .4)
    if k > 0:
        h = clock(t); m = int(h * 12 + .02) * 5 if 17.9 < h < 18.7 else int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; L = Lay(); x = 278
        for ch in s: w = 50 if ch == ":" else 98; L.text((x + w / 2, 300), ch, GL, 168); x += w
        L.text((x + 22, 330), "GMT", IB, 50, a="lm"); L.text((540, 430), "New Year's Eve" if m < 1440 else "1 January 2027", IB, 44, (214, 40, 108) if m >= 1440 else INK); L.put(im, k)
    L = Lay(); [L.text((540, 277 + i * 128), s, GL, 138) for i, s in enumerate(["2027 starts", "at 10am"])]; L.text((540, 494), "in London, on New Year's Eve", IB, 40); L.put(im, fade(t, -1, a("west", .1), .3, .4)); return im
CAPS = [(v("open", 0), "In London, 2027 starts at ten in the morning."), (z("open", .3), None), (v("kir", 5.1), "Because that's when it's midnight here."), (v("kir", 7.86), "This is Kiritimati,"), (v("kir", 9.5), "a tiny island in the middle of the Pacific."), (z("kir", .3), None), (v("west", 13.46), "From here, midnight sets off west."), (z("west", .4), None),
        (v("jap", 17.18), "In Japan, planes will take off in the dark,"), (v("jap", 19.5), "to meet the year's first sunrise"), (v("jap", 21.6), "above the clouds."), (z("jap", .3), None), (v("chi", 23.6), "China is wide enough for five time zones."), (v("chi", 27.45), "It uses one."), (z("chi", .4), None), (v("nep", 29.1), "Nepal sees in the new year"), (v("nep", 30.5), "fifteen minutes before India,"), (v("nep", 33.0), "right next door."), (z("nep", .4), None),
        (v("aus", 34.65), "In Austria, the bells ring at midnight."), (v("aus", 37.1), "And then, the radio plays this."), (z("aus", 3.6), None), (v("lon", 40.05), "Next, London."), (v("lon", 41.9), "In 1833, Greenwich started dropping a ball"), (v("lon", 45.5), "from its roof, so that ships could set their clocks."), (z("lon", .4), None), (v("nyc", 48.95), "Five hours later, New York drops one too."), (z("nyc", .5), None),
        (v("last", 52.45), "And twenty-five hours after it all began,"), (v("last", 55.65), "the last people on Earth get their midnight."), (END - .1, None)]
CTA = lambda t: t + 55.7 - END
def frame(t):
    if t > END + .95: im = N.cached("cta", N.ctabg).copy()
    else: im = globe(t)
    N.cta(im, CTA(t)); L = Lay(); L.text((W / 2, 190), "warmsector.com", IB, 30); L.put(im, 1 - float(smooth(t, END, END + .5)))
    for (p, s), (q, _) in zip(CAPS, CAPS[1:]):
        if s and p - .08 <= t < q - .08: zz = 40; x = F(IB, zz).getlength(s); zz = 36 if x > 900 else 40; x = F(IB, zz).getlength(s); L = Lay(); L.pill((540 - x / 2 - 30, 1528, 540 + x / 2 + 30, 1608), 30); L.text((540, 1568), s, IB, zz); L.put(im, 1 if p < .5 else float(smooth(t, p - .1, p + .06)))
    return np.asarray(im.convert("RGB"))
if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for q in plan(): print(f"{q['n']:15} {q['t0']:.1f} to {q['t1']:.1f} cost {q['cost']:.1f}")
        v = np.diff([lon_(x) for x in np.arange(12, END, .1)]) * 10; k = np.argsort(v)[:1]; print("fastest turn", round(float(v.min()), 1), "deg/s at", 12 + k * .1, "| film", DUR, "print", END)
    else: M.main(frame, HERE, END, DUR)
