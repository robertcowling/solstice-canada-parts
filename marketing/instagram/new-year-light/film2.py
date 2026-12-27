"""'It's already 2027', version 2: a full lap of the world. py film2.py still 2 20 | chunk i n out.mp4"""
import sys, os, math, subprocess, datetime as dt
if __name__ == "__main__" and "film2" not in sys.modules: sys.modules["film2"] = sys.modules["__main__"]
import numpy as np, cv2, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter
import film as N
from film import Lay, F, fade, tag, track, ampm, GL, IR, IB, INK, CREAM, PINK, SUN, smooth, HERE
from earth2 import earth, fireworks, show
from places import P, gmt
W, H, FPS, V, DUR, END, D0 = 1080, 1920, 30, .5, 78.0, 70.45, dt.datetime(2026, 12, 31)
CLOCK = [(0, 9.95), (7.5, 10), (14.6, 10.1), (18.2, 10.55), (19.4, 11), (20.9, 13), (22.1, 15), (23.5, 16), (25.0, 18.5), (26.2, 20), (27.6, 21), (29.1, 22), (30.3, 23), (31.6, 24), (32.8, 27), (34.1, 29), (35.4, 32), (36.8, 34), (39.4, 35),
         (46.8, 35.02), (49.2, 35.45), (51.3, 45.6), (51.7, 46), (54.4, 46.6), (57.2, 47.6), (61.0, 49.6), (63.4, 59), (64.3, 59.1), (66.0, 54.7), (66.9, 54.9), (68.6, 55.97), (DUR, 56.1)]
clock = track(CLOCK); S0, S1 = 18.4, 39.4
LON = [(0, 62), (2.8, 152), (14, 160), (17.6, 160)] + [(x, (24 - clock(x)) * 15 - 42) for x in np.arange(19.0, S1 + .01, .4)] + [(40.2, -196), (42.6, -171.62), (64.2, -171.62), (66.6, -1.6), (DUR, -.6)]
LAT = [(0, 10), (2.4, -4), (14, -3), (19.4, -14), (21, -12), (22.5, 4), (25, 14), (27.6, 10), (29.1, 6), (30.5, 24), (31.8, 27), (33, 6), (34.3, 18), (35.6, 18), (37, 6), (39.4, -8), (42.6, -13.8), (64.2, -13.8), (66.6, 53.4), (DUR, 53.0)]
RAD = [(0, 410), (2.4, 455), (14, 480), (18.4, 498), (40.4, 498), (41.6, 720), (44.6, 17600), (63.9, 19200), (65.1, 490), (65.5, 520), (67.0, 4000), (DUR, 5000)]
lon_, lat_, rad_ = track(LON), track(LAT), track(RAD, True)
def globe(t): return earth(t, lon_(t), lat_(t), rad_(t), clock(t), fine=(("samoa_z9", 700),) if t < 64.9 else (("uk_z7", 700),))
def proj(t, lo, la):
    p, a, b = math.radians(lat_(t)), math.radians(la), math.radians(lo - lon_(t)); R = rad_(t); z = math.sin(p) * math.sin(a) + math.cos(p) * math.cos(a) * math.cos(b)
    return W / 2 + R * math.cos(a) * math.sin(b), 1000 - R * (math.cos(p) * math.sin(a) - math.sin(p) * math.cos(a) * math.cos(b)), z
# ---- the lap: when each place's midnight falls on screen, and a fixed spot for its label that stays clear of the others
def when(h): lo, hi = S0 - 1, S1 + .5; return next(x for x in np.arange(lo, hi, .02) if clock(x) >= h - 1e-3)
def label(n, h, v): return (n, f"{int(h) % 24:02d}:{int(h % 1 * 60):02d} GMT", 34, 28) if v else (n, f"{int(h) % 24:02d}:{int(h % 1 * 60):02d}", 27, 27)
def plan():
    L = []
    for n, la, lo, z, v in P:
        if n == "Auckland": continue
        t0 = when(gmt(z)); a, b, sa, sb = label(n, gmt(z), v); w = (max(F(IB, sa).getlength(a), F(IR, sb).getlength(b)) + 36, 88) if v else (F(IB, 27).getlength(a) + F(IR, 27).getlength(b) + 40, 46)
        ts = np.arange(t0 - .3, min(t0 + (1.7 if n == "New Zealand" else 4.2), 40.6), .1); vis = [x for x in ts if proj(x, lo, la)[2] > .22 and proj(x, lo, la)[0] < 985]; L.append(dict(n=n, la=la, lo=lo, v=v, t0=t0, t1=(vis[-1] if vis else t0 + 1), a=a, b=b, w=w, seed=len(L)))
    done = []
    for q in sorted(L, key=lambda q: (-q["v"], q["t0"])):
        best = None
        for dx, dy in [(s * (q["w"][0] / 2 + k), j) for k in (24, 60, 110) for s in (1, -1) for j in (0, -60, 60, -120, 120, -180, 180)] + [(0, j) for j in (-80, 80, -130, 130, -190, 190)]:
            c = (abs(dx) + abs(dy)) * .02
            for x in np.arange(q["t0"] - .3, q["t1"], .15):
                X, Y, _ = proj(x, q["lo"], q["la"]); cx, cy = X + dx, Y + dy; c += 3 * max(0, q["w"][0] / 2 + 14 - cx, cx + q["w"][0] / 2 + 14 - W) / 10 + 4 * max(0, 545 - cy + q["w"][1] / 2, cy + q["w"][1] / 2 - 1510) / 10
                for o in done:
                    if o["t0"] - .3 <= x <= o["t1"] + .3:
                        OX, OY, _ = proj(x, o["lo"], o["la"]); px, py = OX + o["off"][0], OY + o["off"][1]; ox, oy = (q["w"][0] + o["w"][0]) / 2 + 8 - abs(cx - px), (q["w"][1] + o["w"][1]) / 2 + 8 - abs(cy - py)
                        if ox > 0 and oy > 0: c += 4 + min(ox, oy) * .2
                        if abs(OX - cx) < q["w"][0] / 2 + 8 and abs(OY - cy) < q["w"][1] / 2 + 12: c += 6
                        if abs(X - px) < o["w"][0] / 2 + 8 and abs(Y - py) < o["w"][1] / 2 + 12: c += 6
            if best is None or c < best[0]: best = (c, dx, dy)
        q["off"] = best[1:]; q["cost"] = best[0]
        if q["v"] or best[0] < 14: done.append(q)
    return sorted(done, key=lambda q: q["t0"])
def lap(im, xy, t):
    if not 18.4 < t < 41.2: return im
    Q = N.cached("plan", plan); sh = []
    for q in Q:
        x, y, z = xy(q["lo"], q["la"])
        if z > .12 and -.5 < t - q["t0"] < 4: sh += show(x, y, t, q["t0"], q["seed"], (92 if q["v"] else 54) * (.6 + .4 * z), 4 if q["v"] else 2, .4)
    im = fireworks(im, sh); K = Lay()
    for q in Q:
        x, y, z = xy(q["lo"], q["la"]); al = fade(t, q["t0"] - .3, q["t1"] + .25, .22, .3)
        if al > .01: K.d.line([(x, y), (x + q["off"][0], y + q["off"][1])], fill=CREAM + (int(255 * al),), width=3)
    K.put(im, 1)
    for v in (0, 1):
        for q in Q:
            if q["v"] != v: continue
            x, y, z = xy(q["lo"], q["la"]); al = fade(t, q["t0"] - .3, q["t1"] + .25, .22, .3)
            if al < .01: continue
            L = Lay(); cx, cy = x + q["off"][0], y + q["off"][1]; w, h = q["w"]; L.pill((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 20, CREAM if v else (255, 244, 234, 225))
            if v: L.text((cx, cy - 18), q["a"], IB, 34); L.text((cx, cy + 20), q["b"], IR, 28)
            else: L.text((cx - w / 2 + 16, cy), q["a"], IB, 27, a="lm"); L.text((cx + w / 2 - 16, cy), q["b"], IR, 27, a="rm")
            r = 10 if v else 7; L.d.ellipse((x - r, y - r, x + r, y + r), fill=PINK if v else SUN, outline=CREAM, width=3); L.put(im, al)
    return im
def gmtclock(im, t):
    a = fade(t, 18.5, 41.0, .35, .35)
    if a <= 0: return
    h = clock(t); m = int(h * 6 + .02) * 10; s = f"{m // 60 % 24:02d}:{m % 60:02d}"; L = Lay(); x = 540 - 262
    for ch in s: w = 50 if ch == ":" else 98; L.text((x + w / 2, 300), ch, GL, 168); x += w
    L.text((x + 22, 330), "GMT", IB, 50, a="lm"); L.text((540, 430), "New Year's Eve" if h < 23.99 else "1 January 2027", IB, 44, (214, 40, 108) if h >= 23.99 else INK); L.put(im, a)
TITLES = [(0, 14.2, ["It's already", "2027."], 150), (14.5, 18.4, ["Follow midnight", "round the world"], 124), (41.3, 46.4, ["Want to do", "it twice?"], 136), (46.7, 57.0, ["Party. Lie in.", "Fly to yesterday."], 118), (57.2, 64.2, ["Then do it", "all again."], 136), (65.2, 70.5, ["The first sunrise", "in Britain"], 122)]
CAPS = [(0, "It's ten in the morning on New Year's Eve."), (3.4, "And somewhere, it's already 2027."), (7.7, "On Kiritimati, a coral island in the Pacific,"), (11.15, "it has just struck midnight."), (14.3, "From here, the new year heads west,"), (16.5, "through the night."), (18.3, None),
        (37.55, "And last of all, American Samoa."), (40.9, "But if one midnight isn't enough for you,"), (43.4, "start next door, in Samoa."), (46.2, "See in the new year."), (47.5, "Party hard."), (48.8, "Have a lie-in."), (50.06, "Then take a short flight over the date line,"), (52.7, "to American Samoa,"), (54.3, "where it's still last year."),
        (56.78, "You'll be there for a traditional lunch,"), (58.75, "cooked over hot stones."), (60.8, "And ready, in good time, to see it all again."), (64.45, "And the first sunrise of the year in Britain?"), (67.2, "Just before eight, on the Kent coast."), (69.95, None)]
def samoa(im, xy, t):
    a = fade(t, 45.6, 64.4, .5, .4)
    if a <= 0: return im
    pa, pb = xy(-171.77, -13.83), xy(-170.70, -14.28); im = fireworks(im, show(pa[0] + 70, pa[1] + 40, t, 46.9, 3, 190, 7, .38) + show(pb[0], pb[1] + 40, t, 61.6, 21, 170, 7, .34, .8))
    h = clock(t) - 24; step = round(h * 6) / 6; L = Lay(); xl = xy(-171.13, -13.8)[0]
    for yy in range(600, 1500, 34): L.d.line([(xl, yy), (xl, yy + 18)], fill=CREAM, width=5)
    L.put(im, fade(t, 50.1, 64.3)); L = Lay()
    for x0, w, nm, off, col in ((54, 440, "Samoa", 13, (214, 40, 108)), (590, 440, "American Samoa", -11, INK)):
        if nm != "Samoa" and t < 50.1: continue
        loc = D0 + dt.timedelta(hours=step + off); L.pill((x0, 556, x0 + w, 790), 30); L.text((x0 + 30, 594), nm, IB, 34, a="lm"); L.text((x0 + 30, 660), ampm(loc.hour + loc.minute / 60), GL, 74, a="lm"); L.text((x0 + 30, 736), f"{loc:%A} {loc.day} {loc:%B}", IB, 32, col, a="lm")
    L.put(im, a); tag(im, xy, (-170.70, -14.28), (-330, 230), "Lunch", "from the umu, the earth oven", fade(t, 57.9, 61.6)); L = Lay(); f = float(smooth(t, 51.6, 54.4))
    pts = [((1 - k) ** 2 * pa[0] + k * (1 - k) * (pa[0] + pb[0]) + k * k * pb[0], (1 - k) ** 2 * pa[1] + 2 * k * (1 - k) * (pa[1] - 150) + k * k * pb[1]) for k in np.linspace(0, 1, 80)]; n = int(f * 79)
    for i in range(0, n, 2): L.d.line([pts[i], pts[i + 1]], fill=INK, width=7)
    for p, s in ((pa, "Apia"), (pb, "Pago Pago")): w = F(IB, 34).getlength(s) / 2 + 18; L.pill((p[0] - w, p[1] + 30, p[0] + w, p[1] + 82), 20); L.text((p[0], p[1] + 56), s, IB, 34); L.d.ellipse((p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9), fill=CREAM)
    x, y = pts[n]; L.d.ellipse((x - 17, y - 17, x + 17, y + 17), fill=PINK, outline=CREAM, width=6); L.put(im, a); return im
def frame(t):
    if t > END + .95: im, xy = N.cached("cta", N.ctabg).copy(), None
    else: im, xy = globe(t)
    if xy:
        a = fade(t, 14.4, 41.0, .8, .6); lo = (24 - clock(t)) * 15
        if a > 0:
            L = Lay(); pts = [xy(lo, q) for q in np.arange(-89, 89.1, 1)]
            for p, q in zip(pts, pts[1:]):
                if p[2] > 0 and q[2] > 0: L.d.line([p[:2], q[:2]], fill=(255, 246, 226, 235), width=7)
            g = L.im.filter(ImageFilter.GaussianBlur(14)); g.alpha_composite(L.im.filter(ImageFilter.GaussianBlur(1.6))); L.im = g; L.put(im, a)
        if 1.8 < t < 15: x, y, z = xy(-157.4, 1.9); im = fireworks(im, show(x - 50, y + 40, t, 3.6, 4, 120, 7, .4, .7) + show(x - 50, y + 40, t, 11.9, 9, 120, 6, .36, .7))
        tag(im, xy, (-157.4, 1.9), (-150, 330), "Kiritimati, Kiribati", "midnight (10:00 GMT)", fade(t, 7.8, 14.3)); im = lap(im, xy, t); im = samoa(im, xy, t); gmtclock(im, t)
        tag(im, xy, (1.38, 51.15), (-250, 230), "Kent coast", "7:58am (GMT)", fade(t, 67.5, 71.0))
    for a_, b_, rows, z in TITLES:
        al = fade(t, a_ - (1 if a_ == 0 else 0), b_, .4, .3)
        if al > 0:
            L = Lay()
            for i, s in enumerate(rows): L.text((W / 2, 296 + i * z * .98), s, GL, z)
            L.put(im, al)
    N.cta(im, t + 55.7 - END); L = Lay(); L.text((W / 2, 190), "warmsector.com", IB, 30); L.put(im, 1 - float(smooth(t, END, END + .5))); caps(im, t, CAPS, V)
    return np.asarray(im.convert("RGB"))
def caps(im, t, C, V):
    for (a, s), (b, _) in zip(C, C[1:]):
        if s and (a + V - .08 if a else 0) <= t < b + V - .08: z = 36 if len(s) > 48 else 40; x = F(IB, z).getlength(s); L = Lay(); L.pill((540 - x / 2 - 30, 1528, 540 + x / 2 + 30, 1608), 30); L.text((540, 1568), s, IB, z); L.put(im, float(smooth(t, a + V - .1, a + V + .06)) if a else 1)
def main(frame, here, END, DUR):
    cv2.setNumThreads(1); DUR = float(os.environ.get("UNTIL", DUR))
    if sys.argv[1] == "still":
        os.makedirs(os.path.join(here, "data"), exist_ok=True)
        for s in sys.argv[2:]: Image.fromarray(frame(float(s))).save(os.path.join(here, "data", f"v{float(s):05.1f}.jpg"), quality=92)
    else:
        from multiprocessing import Pool
        i, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; C = int(END * FPS); fr = range(C * i // n, C * (i + 1) // n) if i < n else range(C, int(DUR * FPS))
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "19", "-maxrate", "5M", "-bufsize", "10M", "-preset", "medium", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        with Pool(int(os.environ.get("POOL", 4))) as pool:
            for f in pool.imap(frame, [k / FPS for k in fr]): p.stdin.write(f.tobytes())
        p.stdin.close(); sys.exit(p.wait())
if __name__ == "__main__": main(frame, HERE, END, DUR)
