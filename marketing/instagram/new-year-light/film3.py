"""'2027 starts at 10am': one slow lap of the world, every time zone lighting up as midnight reaches it. py film3.py still 2 20 | chunk i n out.mp4"""
import sys, os, math
if __name__ == "__main__": sys.modules["film3"] = sys.modules["__main__"]
import numpy as np
from PIL import ImageFilter
import film as N, film2 as M
from film import Lay, F, fade, tag, track, GL, IR, IB, INK, CREAM, PINK, SUN, smooth, HERE
from earth2 import earth
from fire import fireworks, show
from places import P, gmt
W, H, FPS, V = 1080, 1920, 30, .5
# old film time (with the voice's half second) -> this cut: the lap runs 1.7 times slower, the Samoa scene is left out
WARP = [(0, 0), (8.22, 6.2), (13.46, 11.44), (14.84, 12.1), (18.4, 15.66), (37.3, 47.8), (40.3, 50.8)]; U = lambda o: float(np.interp(o, *zip(*WARP))); BACK = -13.78; END, DUR = 70.45 + BACK, 78 + BACK
CLOCK = [(0, 9.96), (1.5, 10.0), (12.1, 10.1)] + [(U(a), b) for a, b in M.CLOCK if 18 < a < 39.5] + [(50.4, 35.05), (52.9, 31.2), (54.9, 31.97), (DUR, 32.1)]
clock = track(CLOCK); S0, S1 = U(18.4), U(39.4)
LON = [(0, 142), (2.6, 176), (11.5, 181), (15.0, 180)] + [(x, (24 - clock(x)) * 15 - 24) for x in np.arange(U(19.0), S1 + .01, .6)] + [(50.6, -190), (53.4, -361.6), (DUR, -360.6)]
LAT = [(0, 4), (2.4, -4), (11.5, -3)] + [(U(a), b) for a, b in M.LAT if 19 < a < 39.5] + [(50.6, -8), (53.4, 53.4), (DUR, 53.0)]
RAD = [(0, 440), (2.4, 462), (11.5, 484), (15.6, 502), (50.8, 502), (51.9, 470), (53.9, 4000), (DUR, 5000)]
lon_, lat_, rad_ = track(LON), track(LAT), track(RAD, True)
def reach(h): return next((x for x in np.arange(0, S1 + 1.5, 1 / 60) if clock(x) >= h - 1e-3), 999.)
def zones(t):
    def f(mid):
        T0 = N.cached("reach", lambda: np.array([reach(m) if m >= 10 else 999. for m in mid])); a = t - T0; on = np.clip(a / .5, 0, 1); on = on * on * (3 - 2 * on); return on, np.where(a > 0, np.clip(a / .12, 0, 1) * np.exp(-np.clip(a, 0, None) / 1.0), 0), 1 - float(smooth(t, 51.0, 52.6))
    return f
def globe(t): return earth(t, lon_(t), lat_(t), rad_(t), clock(t), fine=(("uk_z7", 700),), zones=zones(t) if t < 52.7 else None)
def proj(t, lo, la):
    p, a, b = math.radians(lat_(t)), math.radians(la), math.radians(lo - lon_(t)); R = rad_(t); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b)
    return W / 2 + R * math.cos(a) * math.sin(b), 1000 - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
BIG = {"Sydney", "Dubai", "London", "Rio", "New York"}; QUIET = {"American Samoa", "Canberra"}      # Canberra is marked with Sydney; no display over Samoa
def plan():
    L = []
    for n, la, lo, z, v in P:
        if n in ("Auckland", "Fiji"): continue
        t0 = reach(gmt(z)); a, b, sa, sb = M.label(n, gmt(z), v); w = (max(F(IB, sa).getlength(a), F(IR, sb).getlength(b)) + 36, 88) if v else (F(IB, 27).getlength(a) + F(IR, 27).getlength(b) + 40, 46)
        ts = np.arange(t0 - .1, min(t0 + (3.4 if n == "New Zealand" else 5.4), 51.0), .1); vis = [x for x in ts if proj(x, lo, la)[2] > .22 and proj(x, lo, la)[0] < 985]; L.append(dict(n=n, la=la, lo=lo, v=v, t0=t0, t1=(vis[-1] if vis else t0 + 1), a=a, b=b, w=w, seed=len(L)))
    done = []
    for q in sorted(L, key=lambda q: (-q["v"], q["t0"])):
        best = None
        for dx, dy in [(s * (q["w"][0] / 2 + k), j) for k in (24, 60, 110) for s in (1, -1) for j in (0, 60, 120, 180, -60, -120)] + [(0, j) for j in (80, 130, 190, -80, -130)]:
            c = (abs(dx) + abs(dy)) * .02 + (3 if dy < 0 else 0)                                      # labels sit below or beside: the sky above belongs to the fireworks
            for x in np.arange(q["t0"] - .1, q["t1"], .2):
                X, Y, _ = proj(x, q["lo"], q["la"]); cx, cy = X + dx, Y + dy; c += 3 * max(0, q["w"][0] / 2 + 14 - cx, cx + q["w"][0] / 2 + 14 - W) / 10 + 4 * max(0, 545 - cy + q["w"][1] / 2, cy + q["w"][1] / 2 - 1510) / 10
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
def lap(im, xy, t):
    if not S0 < t < 52: return im
    Q = N.cached("plan", plan); sh = []
    for q in Q:
        x, y, z = xy(q["lo"], q["la"])
        if z > .1 and -.8 < t - q["t0"] < 6 and q["n"] not in QUIET: big = q["n"] in BIG; sh += show(x, y - 14, t, q["t0"] + .1, q["seed"], (178 if big else 128 if q["v"] else 74) * (.62 + .38 * z), 7 if big else 4 if q["v"] else 2, .36 if big else .45, .9)
    im = fireworks(im, sh, (540, 1000, rad_(t))); K = Lay(); al = {q["n"]: fade(t, q["t0"] - .1, q["t1"] + .25, .25, .35) for q in Q}
    for q in Q:
        x, y, z = xy(q["lo"], q["la"])
        if al[q["n"]] > .01: K.d.line([(x, y), (x + q["off"][0], y + q["off"][1])], fill=CREAM + (int(255 * al[q["n"]]),), width=3)
    K.put(im, 1)
    for v in (0, 1):
        for q in Q:
            if q["v"] != v or al[q["n"]] < .01: continue
            x, y, z = xy(q["lo"], q["la"]); L = Lay(); cx, cy = x + q["off"][0], y + q["off"][1]; w, h = q["w"]; L.pill((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 20, CREAM if v else (255, 244, 234, 225))
            if v: L.text((cx, cy - 18), q["a"], IB, 34); L.text((cx, cy + 20), q["b"], IR, 28)
            else: L.text((cx - w / 2 + 16, cy), q["a"], IB, 27, a="lm"); L.text((cx + w / 2 - 16, cy), q["b"], IR, 27, a="rm")
            r = 10 if v else 7; L.d.ellipse((x - r, y - r, x + r, y + r), fill=PINK if v else SUN, outline=CREAM, width=3); L.put(im, al[q["n"]])
    return im
def gmtclock(im, t):
    a = fade(t, S0 + .1, 50.7, .35, .35)
    if a <= 0: return
    h = clock(t); m = int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; L = Lay(); x = 540 - 262
    for ch in s: w = 50 if ch == ":" else 98; L.text((x + w / 2, 300), ch, GL, 168); x += w
    L.text((x + 22, 330), "GMT", IB, 50, a="lm"); L.text((540, 430), "New Year's Eve" if h < 23.99 else "1 January 2027", IB, 44, (214, 40, 108) if h >= 23.99 else INK); L.put(im, a)
TITLES = [(0, 11.6, ["2027 starts", "at 10am"], 138), (11.9, 15.6, ["Follow midnight", "round the world"], 124), (51.6, END, ["The first sunrise", "in Britain"], 122)]
CAPS = [(0, "This New Year's Eve,"), (1.35, "2027 starts at ten in the morning, UK time."), (6.05, "That's when midnight strikes on Kiritimati,"), (8.86, "a coral island in the Pacific."), (11.5, "From here, the new year heads west,"), (13.8, "through the night."), (15.6, None),
        (U(38.05) - V, "And last of all, American Samoa."), (50.7, "And the first sunrise of the year in Britain?"), (53.42, "Just before eight, on the Kent coast."), (56.17, None)]
def frame(t):
    if t > END + .95: im, xy = N.cached("cta", N.ctabg).copy(), None
    else: im, xy = globe(t)
    if xy:
        a = fade(t, 11.8, 50.6, .8, .6); lo = (24 - clock(t)) * 15
        if a > 0:
            L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
            for p, q in zip(pts, pts[1:]):
                if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 246, 226, 235), width=7)
            g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.6))); L.im = g; L.put(im, a)
        if t < 14: x, y, z = xy(-157.4, 1.9); im = fireworks(im, show(x - 70, y - 10, t, 1.0, 4, 185, 10, .44, .85) + show(x - 70, y - 10, t, 8.4, 9, 185, 7, .4, .85), (540, 1000, rad_(t)))
        tag(im, xy, (-157.4, 1.9), (-190, 250), "Kiritimati, Kiribati", "midnight (10:00 GMT)", fade(t, 5.9, 11.7)); im = lap(im, xy, t); gmtclock(im, t); tag(im, xy, (1.38, 51.15), (-250, 230), "Kent coast", "7:58am (GMT)", fade(t, 53.7, 57.2))
    for a_, b_, rows, z in TITLES:
        al = fade(t, a_ - (1 if a_ == 0 else 0), b_, .4, .3)
        if al > 0:
            L = Lay()
            for i, s in enumerate(rows): L.text((W / 2, (277 if a_ == 0 else 296) + i * z * .93), s, GL, z)
            if a_ == 0: L.text((W / 2, 501), "on New Year's Eve, UK time", IB, 40)
            L.put(im, al)
    N.cta(im, t + 55.7 - END); L = Lay(); L.text((W / 2, 190), "warmsector.com", IB, 30); L.put(im, 1 - float(smooth(t, END, END + .5))); M.caps(im, t, CAPS, V)
    return np.asarray(im.convert("RGB"))
if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for q in plan(): print(f"{q['n']:15} T {q['t0']:.1f} to {q['t1']:.1f}  cost {q['cost']:.1f}")
    else: M.main(frame, HERE, END, DUR)
