"""'2027 starts at 10am on New Year's Eve', in the solstice Reels' colours. py film8.py still 2 20 | plan | chunk i n out.mp4"""
import sys, os, math, json
if __name__ == "__main__": sys.modules["film8"] = sys.modules["__main__"]
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter1d
import film as N, film2 as M, earth7 as E, fire
from film import F, fade, track, GL, IR, IB, smooth, HERE
from places import P, gmt
W, H, FPS, CY = 1080, 1920, 30, 1045; PAPER, GOLD, STONE, CORAL, DARK = E.PAPER, E.GOLD, E.STONE, (240, 150, 132), (19, 17, 31)
fire.PAL = [(fire.CREAM, fire.GOLD), (fire.GOLD, fire.AMBER), (fire.CREAM, fire.AMBER), (fire.GOLD, fire.CREAM)]; fire.KIND = ["peony", "chrys", "peony", "ring", "chrys", "peony", "chrys"]
K = json.load(open(os.path.join(HERE, "voice/v8/marks.json"))); a = lambda n, d=0.: K[n][0] + d; z = lambda n, d=0.: K[n][1] + d; v = lambda n, q: K[n][0] + q - K[n][2]
END, DUR = K["print"][0] - .5, K["dur"]; TUNE = z("vie", .15)
clock = track([(0, -15.0), (.45, -10.0), (1.4, 3.2), (2.2, 9.1), (3.0, 9.93), (v("here", 5.38), 10.0), (a("west"), 10.15), (17.5, 11.0), (v("aus", 16.96), 13.0), (20.7, 13.5), (21.3, 14.0), (21.9, 14.5), (22.3, 15.0), (22.9, 16.0), (28.0, 16.4), (v("nep", 23.4), 18.25), (v("nep", 25.0), 18.5), (34.2, 19.3), (36.3, 20.0), (38.6, 21.0), (42.2, 21.4), (43.6, 22.0), (v("vie", 28.38), 23.0),
               (z("spa"), 23.8), (v("lon", 43.98), 24.0), (69.6, 26.2), (v("sou", 38.52), 27.0), (z("sou"), 27.5), (v("nyc", 43.2), 29.0), (80.6, 30.0), (82.4, 32.0), (83.4, 33.0), (84.6, 34.0), (v("last", 49.72), 35.0), (DUR, 35.0)])
_g = np.arange(-6, DUR + 6, 1 / 30)
def glide(keys, s): q = track([(-6, keys[0][1])] + keys + [(DUR + 6, keys[-1][1])]); w = gaussian_filter1d(np.array([q(x) for x in _g]), s * 30); return lambda t: float(np.interp(t, _g, w))
lon_ = glide([(0, 356), (4.0, 352), (6.6, 280), (9.4, 203), (14, 197), (17.3, 166), (20.3, 140), (24.3, 132), (28.5, 106), (32.5, 84), (36, 54), (41.5, 50), (46.5, 17), (53.6, 17), (58, 2), (63.5, -3), (66.8, -8), (72.5, -58), (77, -64), (80.5, -84), (84, -112), (88, -148), (90.5, -167), (92.5, -171.3), (DUR, -171.3)], .95)
lat_ = glide([(0, 34), (4.4, 33), (9.4, -2), (14, -5), (19.4, -25), (24.3, -24), (28.5, 28), (32.5, 25), (36, 21), (41.5, 21), (47.5, 45), (54, 45), (60, 45), (66.5, 47), (73, -14), (76.5, -13), (80.5, 12), (84, 13), (90.5, -12), (DUR, -13.5)], 1.3)
rad_ = glide([(0, 480), (14, 480), (20, 680), (24.6, 680), (29.5, 640), (33, 660), (36.8, 1150), (41.5, 1150), (46.5, 1250), (49.5, 1600), (53.8, 1600), (58, 1200), (65.6, 1150), (71.8, 560), (84.5, 540), (91, 700), (DUR, 730)], 1.4)
def reach(h): return next((x for x in np.arange(0, END, 1 / 60) if clock(x) >= h - 1e-3), 999.)
def zones(t):
    def f(mid): T0 = N.cached("reach", lambda: np.array([reach(min(m, 35.0)) if m >= 10 else 999. for m in mid])); q = t - T0; on = np.clip(q / .9, 0, 1); return on * on * (3 - 2 * on), np.where(q > 0, np.clip(q / .25, 0, 1) * np.exp(-np.clip(q, 0, None) / .8) * .7, 0), float(smooth(t, a('west', -.6), a('west', .8)))
    return f
def proj(t, lo, la):
    R = rad_(t); p, A_, b = math.radians(lat_(t)), math.radians(la), math.radians(lo - lon_(t)); q = math.sin(p) * math.sin(A_) + math.cos(p) * math.cos(A_) * math.cos(b); return W / 2 + R * math.cos(A_) * math.sin(b), CY - R * (math.cos(p) * math.sin(A_) - math.sin(p) * math.cos(A_) * math.cos(b)), q
class Lay:                                                                                                  # the solstice films' type: cream and gold with a soft dark shadow
    def __init__(s): s.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def text(s, xy, x, f, z_, fill=PAPER, a="mm"): s.d.text(xy, x, font=F(f, z_), fill=fill, anchor=a)
    def card(s, b, rad=14): s.d.rounded_rectangle([int(q) for q in b], rad, fill=DARK + (232,), outline=(74, 66, 100, 255), width=2)
    def put(s, im, al, shadow=False):
        if al < .004: return
        if shadow: m = s.im.getchannel("A").filter(ImageFilter.GaussianBlur(12)).point(lambda q: int(min(255, q * 1.5) * al)); im.alpha_composite(Image.merge("RGBA", [Image.new("L", (W, H), c) for c in (10, 8, 20)] + [m]))
        if al < .999: s.im.putalpha(s.im.getchannel("A").point(lambda q: int(q * al)))
        im.alpha_composite(s.im)
SKIP = {"Auckland", "Fiji", "Karachi", "Bangkok", "Newfoundland", "Denver", "Reykjavik", "Lima", "Paris", "Lagos", "Buenos Aires", "Singapore", "Mexico City", "Cape Town", "Hawaii"}
MORE = [("Ushuaia", -54.8, -68.3, "America/Argentina/Ushuaia", 1), ("Adelaide", -34.93, 138.6, "Australia/Adelaide", 1), ("Darwin", -12.46, 130.84, "Australia/Darwin", 1), ("Kathmandu", 27.7, 85.3, "Asia/Kathmandu", 1), ("Vienna", 48.2, 16.4, "Europe/Vienna", 1), ("Madrid", 40.4, -3.7, "Europe/Madrid", 1)]
AUS = {"Sydney": 1, "Adelaide": 2, "Brisbane": 3, "Darwin": 4, "Perth": 5}; HOLD = {**{q: 25.0 for q in AUS}, "Canberra": 25.0, "Beijing": 29.2, "Vienna": 55.1, "New Zealand": 19.7, "Hawaii": v("last", 49.8), "Dubai": 38.2, "Ushuaia": 77.8, "Rio": 76.6, "American Samoa": v("sam", 53.6), "Kathmandu": 34.6, "Delhi": 34.6, "London": 69.0}
def plan():
    L = []
    for n, la, lo, zz, q in P + MORE:
        if n in SKIP: continue
        t0 = reach(gmt(zz)) if n != "Madrid" else a("spa", .3); A_, b, sa, sb = M.label(n, gmt(zz), 1); w = (max(F(IB, 34).getlength(A_), F(IB, 27).getlength(b)) + 34, 86); vo = n in AUS or q
        ts = np.arange(t0, min(HOLD.get(n, z("spa", .2) if n == "Madrid" else t0 + 3.6), END), .1); vis = [x for x in ts if proj(x, lo, la)[2] > .25]; L.append(dict(n=n, la=la, lo=lo, v=1 if vo else 0, t0=t0, t1=vis[-1] if vis else t0 + 1, a=A_, b=b, w=w))
    done = []
    for q in sorted(L, key=lambda q: (-q["v"], q["t0"])):
        best = None
        for dx, dy in [(s * (q["w"][0] / 2 + k), j) for k in (34, 70, 120) for s in (1, -1) for j in (0, 60, 120, 180, -60, -120)] + [(0, j) for j in (90, 140, 200, -90, -140, -200)]:
            c = (abs(dx) + abs(dy)) * .02
            for x in np.arange(q["t0"], q["t1"], .2):
                X, Y, _ = proj(x, q["lo"], q["la"]); cx, cy = X + dx, Y + dy; c += 3 * max(0, q["w"][0] / 2 + 14 - cx, cx + q["w"][0] / 2 + 14 - W) / 10 + 4 * max(0, 570 - cy + q["w"][1] / 2, cy + q["w"][1] / 2 - 1500) / 10
                for o in done:
                    if o["t0"] - .1 <= x <= o["t1"] + .3:
                        OX, OY, _ = proj(x, o["lo"], o["la"]); px, py = OX + o["off"][0], OY + o["off"][1]; ox, oy = (q["w"][0] + o["w"][0]) / 2 + 8 - abs(cx - px), (q["w"][1] + o["w"][1]) / 2 + 8 - abs(cy - py)
                        if ox > 0 and oy > 0: c += 4 + min(ox, oy) * .2
                        if abs(OX - cx) < q["w"][0] / 2 + 24 and abs(OY - cy) < q["w"][1] / 2 + 24: c += 6
                        if abs(X - px) < o["w"][0] / 2 + 24 and abs(Y - py) < o["w"][1] / 2 + 24: c += 6
            if best is None or c < best[0]: best = (c, dx, dy)
        best = {"Brisbane": (0, 170, -70), "Sydney": (0, 200, 40), "Canberra": (0, 60, 190), "Adelaide": (0, -70, 160), "Darwin": (0, 0, -110), "Perth": (0, -30, 105), "Vienna": (0, 0, -130)}.get(q["n"], best)      # Australia placed by hand
        q["off"] = best[1:]; q["cost"] = best[0]
        if q["v"] or best[0] < 14: done.append(q)
    return sorted(done, key=lambda q: q["t0"])
def label(im, x, y, off, w, h, s1, s2, al, badge=None):
    if al < .01: return
    L = Lay(); cx, cy = x + off[0], y + off[1]; L.d.line([(x, y), (cx, cy)], fill=PAPER + (200,), width=2); L.card((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)); L.text((cx, cy - 17), s1, IB, 34); L.text((cx, cy + 21), s2, IB, 27, GOLD)
    if badge: L.d.ellipse((x - 25, y - 25, x + 25, y + 25), fill=GOLD, outline=DARK, width=3); L.text((x, y), str(badge), IB, 34, DARK)
    else: L.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=GOLD, outline=PAPER, width=3)
    L.put(im, al)
DAN = np.array([(8.5, 47.95), (10, 48.4), (11.4, 48.77), (12.1, 49.02), (13.47, 48.57), (14.29, 48.31), (15.6, 48.4), (16.4, 48.22), (17.1, 48.14), (18.1, 47.75), (18.85, 47.82), (19.05, 47.5), (18.9, 46.6), (18.85, 45.9), (19, 45.5), (19.85, 45.25), (20.47, 44.82), (21.4, 44.8), (22.5, 44.6), (22.7, 44.2), (22.9, 43.99), (24, 43.75), (25.5, 43.65), (26, 43.88), (27.3, 44.15), (28, 44.35), (27.95, 45.25), (28.8, 45.3), (29.7, 45.2)])
def danube(im, xy, t):                                                                                      # the river itself lights up from its source to the Black Sea while the waltz plays
    al = fade(t, TUNE - .1, a("spa", 1.4), .2, .8)
    if al <= 0: return
    f = float(np.clip((t - TUNE) / 4.2, 0, 1)); f = f * f * (3 - 2 * f); k = np.linspace(0, 1, 400); u = np.linspace(0, 1, len(DAN)); pts = [xy(np.interp(q, u, DAN[:, 0]), np.interp(q, u, DAN[:, 1]))[:2] for q in k[k <= max(f, .004)]]; L = Lay()
    if len(pts) > 1: L.d.line(pts, fill=(130, 190, 255, 255), width=20, joint="curve"); g = L.im.filter(ImageFilter.GaussianBlur(14)); L.im = g; L.d = ImageDraw.Draw(g); L.d.line(pts, fill=(70, 130, 235, 255), width=13, joint="curve"); L.d.line(pts, fill=(214, 234, 255, 255), width=5, joint="curve")
    x, y = pts[-1]; L.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(240, 248, 255, 255)); L.put(im, al)
def samoa(im, xy, t):                                                                                       # two neighbours, one midnight, two dates
    al = fade(t, v("sam", 53.7), 95, .5); L = Lay(); p, q = xy(-172.1, -13.7), xy(-170.7, -14.3)
    if al <= 0: return
    pts = [xy(-171.25, la)[:2] for la in np.linspace(-6, -22, 17)]
    for i in range(0, 16, 2): L.d.line([pts[i], pts[i + 1]], fill=PAPER + (255,), width=5)
    for (x, y), cx, n, d, k2 in ((p[:2], 285, "Samoa", "Saturday 2 January", 1), (q[:2], 795, "American Samoa", "Friday 1 January", 0)):
        L.d.line([(x, y), (cx, 1270)], fill=PAPER + (210,), width=3); L.d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=GOLD, outline=PAPER, width=3); L.d.rounded_rectangle((cx - 235, 1262, cx + 235, 1442), 18, fill=DARK + (240,), outline=GOLD + (255,) if k2 else (74, 66, 100, 255), width=3)
        L.text((cx, 1306), n, IB, 40); L.text((cx, 1358), "midnight", IB, 34, STONE); L.text((cx, 1406), d, IB, 38, GOLD)
    L.put(im, al)
def globe(t):
    R0 = rad_(t); im, xy = E.earth(t, lon_(t), lat_(t), R0, clock(t), CY, zones(t)); al = fade(t, a("west", -.4), a("sam", .8), .8, .7) * (1 - .75 * float(smooth(R0, 800, 1100))); lo = (24 - clock(t)) * 15
    if al > 0:                                                                                              # the midnight line
        L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
        for p, q in zip(pts, pts[1:]):
            if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 240, 206, 255), width=6)
        g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.4))); L.im = g; L.put(im, al)
    Q = N.cached("plan", plan); b = np.zeros((H // 4, W // 4), np.float32); X, Y = np.meshgrid(np.arange(W // 4) * 4., np.arange(H // 4) * 4.); sh = []
    for q in Q:
        s = t - q["t0"]; x, y, d = xy(q["lo"], q["la"])
        if 0 < s < 3 and d > .2: rr = 34 + 60 * min(s, 1.6); b += min(s / .25, 1) * math.exp(-max(s - .25, 0) / .8) * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * rr * rr))
    if b.max() > .004: q = np.asarray(im.convert("RGB"), np.float32); m = np.clip(cv2.resize(b, (W, H)), 0, 1)[..., None]; im = Image.fromarray((255 - (255 - q) * (1 - m * np.array((1., .80, .48), np.float32) * .75)).clip(0, 255).astype(np.uint8)).convert("RGBA")
    for lo, la, dx, dy, t0, sd, r_, n in ((-157.4, 1.9, -10, -40, v("kir", 5.45), 9, 180, 5), (151.2, -33.9, 210, -60, v("aus", 17.1), 12, 130, 2), (-.13, 51.5, -190, -60, v("lon", 44.0), 9, 190, 4), (-170.7, -14.3, 60, -190, v("last", 49.9), 12, 170, 4)): x, y, d = xy(lo, la); sh += fire.show(x + dx, y + dy, t, t0, sd, r_, n, .4, .7) if d > .2 else []
    if sh:
        lim = min(R0, 900); fix = []
        for x, y, A_, S, r_, kd in sh: d = math.hypot(x - 540, y - CY); k = min(1, (lim - r_ * 1.12) / max(d, 1)); fix.append((min(max(540 + (x - 540) * k, 190), 890), max(CY + (y - CY) * k, 720), A_, S, r_, kd))
        im = fire.fireworks(im, fix, (540, CY, R0))
    danube(im, xy, t)
    sc = float(smooth(R0, 505, 640)); yy = np.arange(H, dtype=np.float32); s = np.maximum(np.clip((610 - yy) / 190, 0, 1) * .94, np.clip((yy - 1480) / 170, 0, 1) * .9)[:, None, None] * sc       # dark top and foot when the globe fills the frame
    if sc > .01: q = np.asarray(im.convert("RGB"), np.float32); im = Image.fromarray((q * (1 - s) + np.array(E.BG, np.float32) * s).astype(np.uint8)).convert("RGBA")
    for q in Q:
        x, y, d = xy(q["lo"], q["la"]); label(im, x, y, q["off"], *q["w"], q["a"], q["b"], fade(t, q["t0"], q["t1"] + .3, .3, .4) * (d > .1), AUS.get(q["n"]))
    x, y, _ = xy(-157.4, 1.9); label(im, x, y, (-150, 250), 440, 118, "Kiritimati, Kiribati", "midnight at 10:00 GMT", fade(t, v("kir", 5.3), a("west", 1.4)))
    samoa(im, xy, t)
    x, y, _ = xy(50.5, 20); label(im, x, y, (0, 190), 470, 110, "The Empty Quarter", "sand, and hardly a light", fade(t, v("ara", 27.9), z("ara", .5)))
    x, y, _ = xy(-125, -60); label(im, x, y, (-70, -115), 330, 96, "Still daylight", "just over the horizon", fade(t, v("sou", 38.9), z("sou", .9))); return im
#        from               to                gold line                          big                    under
HEAD = [(-1, a("west", .1), None, ["2027 starts", "at 10am"], "on New Year's Eve (GMT)"), (v("aus", 16.3), 24.9, "Australia: five midnights", None, None), (a("chi", .1), 29.3, "China: just one", None, None), (a("nep"), 34.4, "Nepal: 15 minutes before India", None, None), (a("ara"), z("ara", .5), "Arabia: the Empty Quarter", None, None), (a("sou"), z("sou", .8), "South America: midsummer midnight", None, None), (a("vie"), TUNE - .1, "Austria: midnight on the radio", None, None),
        (TUNE, a("spa", -.1), "Now playing, as it does every New Year", ["The Blue", "Danube"], None), (a("spa", .1), z("spa", .6), "Spain: an hour before Britain", None, None), (a("last", 1.6), a("sam", 1.2), "American Samoa: the last midnight", None, None), (a("sam", 1.4), END, "Samoa: a whole day ahead", None, None)]
def head(im, t):
    L = Lay(); L.text((540, 118), "warmsector.com", IB, 34, STONE); L.put(im, 1 - float(smooth(t, END, END + .5)))
    for p, q, g, big, u in HEAD:
        k = fade(t, p, q, .3, .3)
        if k < .01: continue
        L = Lay()
        if g: L.text((540, 196), g, IB, 40, GOLD)
        if big: [L.text((540, 304 + i * 132), s, GL, 142, GOLD if i else PAPER) for i, s in enumerate(big)]
        if u: L.text((540, 524), u, IB, 44)
        L.put(im, k, True)
    k = fade(t, a("west", .2), TUNE - .1, .4, .3) + fade(t, a("spa", .1), END + .1, .4, .3)
    if k > 0:
        h = clock(t); m = int(h * 12 + .02) * 5 if 17.9 < h < 18.7 else int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; L = Lay(); x = 278
        for ch in s: w = 50 if ch == ":" else 98; L.text((x + w / 2, 320), ch, GL, 168); x += w
        L.text((x + 22, 350), "GMT", IB, 50, a="lm"); L.text((540, 446), "New Year's Eve" if m < 1440 else "New Year's Day", IB, 44, PAPER if m < 1440 else GOLD); L.put(im, min(k, 1), True)
CAPS = [(v("open", 0), "2027 starts at ten in the morning,"), (v("open", 2.35), "on New Year's Eve."), (z("open", .4), None), (v("here", 4.38), "Because that's when it's midnight here."), (z("here", .3), None), (v("kir", 4.95), "This is Kiritimati,"), (v("kir", 6.42), "a tiny island in the middle of the Pacific."), (z("kir", .3), None),
        (v("west", 11.54), "From here, midnight heads west."), (v("west", 14.2), "And it gets strange."), (z("west", .4), None), (v("aus", 16.58), "Australia has five different midnights."), (z("aus", .6), None), (v("chi", 17.96), "China is even bigger,"), (v("chi", 19.6), "but they only have one."), (z("chi", .5), None),
        (v("nep", 23.16), "Nepal gets there fifteen minutes before India,"), (v("nep", 25.3), "right next door."), (z("nep", .4), None), (v("ara", 25.9), "Across Arabia, midnight crosses"), (v("ara", 27.75), "the Empty Quarter."), (v("ara", 29.3), "The biggest sand desert on Earth,"), (v("ara", 31.55), "with hardly a light to be seen."), (z("ara", .4), None), (v("vie", 26.77), "In Austria, the bells ring."), (v("vie", 29.4), "And then, every year, the radio plays"), (v("vie", 31.5), "The Blue Danube."), (z("vie", .2), None),
        (v("spa", 33.58), "Spain sits right below Britain."), (v("spa", 35.6), "But it gets midnight a whole hour sooner."), (v("spa", 39.5), "It changed its clocks in 1940,"), (v("spa", 41.3), "and never changed them back."), (z("spa", .4), None), (v("lon", 43.56), "Then, London."), (z("lon", .9), None), (v("sou", 36.24), "At the southern tip of South America,"), (v("sou", 38.45), "midnight isn't even properly dark."), (v("sou", 40.8), "It's midsummer there."), (z("sou", .5), None), (v("nyc", 42.75), "New York waits another two hours."), (z("nyc", .5), None),
        (v("last", 47.3), "And the very last people?"), (v("last", 49.72), "American Samoa."), (v("last", 51.2), "Twenty-five hours after the first."), (z("last", .2), None), (v("sam", 53.52), "But right next door, in Samoa,"), (v("sam", 55.9), "they've already had a whole day of 2027."), (END - .1, None)]
def printim(): im = Image.open(os.path.join(N.ROOT, "products/shop/skies-dusk-framed.jpg")).convert("RGB"); return im
def cta(im, t):
    k = float(smooth(t, END - .7, END - .04))
    if k <= 0: return
    bg = N.cached("bg7", lambda: Image.fromarray(E.sky(W, H).clip(0, 255).astype(np.uint8)).convert("RGBA")).copy(); bg.putalpha(int(255 * k)); im.alpha_composite(bg)
    if t < END: return
    u = 1 - (1 - float(smooth(t, END, END + 1.2))) ** 2; p = N.cached("print7", printim); s = 1 + .025 * (t - END) / 8; hh = int(900 * s); ww = int(hh * p.width / p.height)
    if ww > 860 * s: ww = int(860 * s); hh = int(ww * p.height / p.width)
    L = Lay(); y = int(1000 - hh / 2 + 70 * (1 - u)); m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).rounded_rectangle((540 - ww // 2 - 10, y - 10, 540 + ww // 2 + 10, y + hh + 10), 24, fill=70); L.im.paste(GOLD, (0, 0), m.filter(ImageFilter.GaussianBlur(40))); q = p.resize((ww, hh), Image.LANCZOS).convert("RGBA"); r = Image.new("L", (ww, hh), 0); ImageDraw.Draw(r).rounded_rectangle((0, 0, ww - 1, hh - 1), 18, fill=255); q.putalpha(r); L.im.alpha_composite(q, (540 - ww // 2, y)); L.put(im, u)
    L = Lay(); L.text((540, 290), "Your whole year,", GL, 112); L.text((540, 404), "in light.", GL, 112, GOLD); L.put(im, float(smooth(t, END + .5, END + 1.1)))
    L = Lay(); L.text((540, 1520), "Every sunrise and sunset, any place, any year from 1940", IB, 34, STONE); L.d.rounded_rectangle((270, 1562, 810, 1668), 53, fill=GOLD); L.text((540, 1614), "warmsector.com", IB, 50, DARK); L.put(im, float(smooth(t, END + 1.6, END + 2.2)))
def frame(t):
    im = globe(t) if t < END else Image.new("RGBA", (W, H), E.BG + (255,)); head(im, t); cta(im, t)
    for (p, s), (q, _) in zip(CAPS, CAPS[1:]):
        if s and p - .08 <= t < q - .08: zz = 46 if F(IB, 46).getlength(s) < 900 else 41; w = F(IB, zz).getlength(s); L = Lay(); L.card((540 - w / 2 - 30, 1540, 540 + w / 2 + 30, 1632), 16); L.text((540, 1586), s, IB, zz); L.put(im, 1 if p < .5 else float(smooth(t, p - .1, p + .06)))
    return np.asarray(im.convert("RGB"))
def cover():
    im, xy = E.earth(3., 353, 36, 500, 9.95, 1190, None); L = Lay(); L.text((540, 408), "2027 starts", GL, 186); L.text((540, 582), "at 10am", GL, 186, GOLD); L.put(im, 1, True)
    b = Lay(); b.d.rounded_rectangle((225, 1500, 855, 1604), 52, fill=GOLD); b.text((540, 1551), "on New Year's Eve (GMT)", IB, 46, DARK); b.put(im, 1); c = Lay(); c.text((540, 118), "warmsector.com", IB, 34, STONE); c.put(im, 1); return im.convert("RGB")
if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for q in plan(): print(f"{q['n']:15} {q['t0']:.1f} to {q['t1']:.1f} cost {q['cost']:.1f}")
        d = np.diff([lon_(x) for x in np.arange(12, END, .1)]) * 10; k = int(np.argmin(d)); print("fastest turn", round(float(d.min()), 1), "deg/s at", round(12 + k * .1, 1), "| film", DUR, "tune", TUNE, "print", END)
    else: M.main(frame, HERE, END, DUR)
