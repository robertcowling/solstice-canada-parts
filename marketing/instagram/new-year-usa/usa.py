"""'America's New Year starts at 9am': from Guam to American Samoa. py usa.py still OUT t t | cover OUT.jpg | chunk i n out.mp4. Timed by voice/marks.json."""
import os, sys
if __name__ == "__main__": sys.modules["usa"] = sys.modules["__main__"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.abspath(HERE + "/../new-year-kit"))
import script; from kit import *
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d
C1 = a("gua", 1, -.45); C2 = z("go", d=.55); GUA = a("gua", 1, .5); PIC = a("pic", 1, .5); PUE = a("pue", 0, .9); TUNE = z("nyc", d=.5); NYC = z("nyc", d=.25); CHI, IDA, LAX = a("wes", 0, .15), a("wes", 1, .7), a("wes", 2, .5); IN, OUT = a("ala", 0, .7), z("ala", d=.4); ALA = a("ala", 0, .15); HAW = a("haw", 0, .4); SAM = a("sam", 0, 1.2)
clock = [(0, -4.2), (1.3, 6.5), (2.6, 13.8), (C1, 13.93), (GUA, 14.0), (a("go", 0, .4), 14.02), (C2 + .8, 23.2), (PIC, 24.0), (z("pic"), 24.03), (PUE, 28.0), (z("pue"), 28.05), (a("nyc", 1), 28.8), (NYC - .1, 28.98), (NYC, 29.0), (z("aul"), 29.05), (CHI, 30.0), (CHI + 1.0, 30.03), (IDA, 31.0), (z("wes", 1), 31.05), (LAX, 32.0), (z("wes"), 32.03), (ALA, 33.0), (z("ala"), 33.03), (HAW, 34.0), (z("haw"), 34.05), (SAM, 35.0), (K["dur"], 35.02)]
_p = PchipInterpolator(*np.array(clock).T); _x = np.arange(0, K["dur"], 1 / 60); _h = _p(_x); reach = lambda h: float(_x[min(int(np.searchsorted(_h, h - 1e-3)), len(_x) - 1)]) if h > 14 and h <= 35 else (C1 - .4 if h < 14 else GUA) if h <= 14 else 999.
S = Film("usa", script, clock, [[(0, -97, 39, 1010, 1120), (z("hook"), -97.5, 39, 1030, 1120), (C1 + .5, -96, 38.5, 1060, 1100)], [(C1 - .5, 146, 15, 760, 1050), (z("gua"), 143, 15, 830, 1050), (a("go", 0, .3), 141, 16, 800, 1050), (C2 + .5, 92, 24, 640, 1050)],
        [(C2 - .5, -52, 32, 640, 1050), (a("pic", 0, .9), -78, 35.6, 2100, 1010), (z("pic"), -78, 35.5, 2350, 1010), (a("pue", 0, 1.1), -67.5, 21.5, 1700, 1010), (z("pue"), -67.2, 21.0, 1800, 1010), (a("nyc", 0, 1.1), -74.5, 41.0, 2150, 1080), (TUNE, -74.4, 41.2, 2350, 1080), (TUNE + 3.6, -80, 40.5, 1250, 1060), (z("aul"), -82, 40, 1250, 1060), (a("wes", 0, .6), -89, 40.6, 1350, 1040), (z("wes", 0), -90, 40.6, 1350, 1040), (a("wes", 1, 1.1), -108, 41.8, 1350, 1040), (z("wes", 1), -110, 41.6, 1350, 1040), (a("wes", 2, 1.0), -113, 37.0, 1350, 1040), (z("wes"), -114, 37.0, 1350, 1040),
         (IN + .8, -150, 60, 1000, 1040), (OUT, -160, 40, 760, 1050), (a("haw", 0, 1.0), -157.5, 22.5, 1000, 1050), (z("haw"), -158, 21, 1000, 1050), (a("sam", 0, 1.3), -170, -11, 900, 1050), (z("sam"), -170, -11.5, 960, 1050), (a("ask", 0, 1.8), -122, 27, 700, 1120), (K["dur"], -118, 29, 720, 1120)]], reach, cuts=[C1, C2])
S.lines = 1e9
def closeup(t):
    u = (t - IN) / (OUT - IN); im, xy = CL.close(t, "diomede", -168.990, 65.768, .235 - .025 * ss(u, 0, 1), (ss(t, IN, IN + 1.2), 1.), (0, 0), 1060); im = shade(im, 1); see = a("ala", 2, .1)
    k = ss(t, IN + .8, IN + 1.8); P = [xy(-168.977, la)[:2] for la in np.linspace(65.7575, 65.7915, 25)]
    for i in range(0, 24, 3): line(im, [P[i], P[i + 1]], .85 * k * fade(t, IN, OUT + .6, .3, .3), 1., CORAL, 5)
    label(im, xy, t, "Little Diomede, Alaska", 65.7535, -168.932, IN + .7, OUT + .4, "b", "midnight (09:00 GMT)", 30, False); label(im, xy, t, "Big Diomede, Russia", 65.7865, -169.058, see, OUT + .4, "a", "already 9pm, 1 January", -60, False, CORAL)
    al = fade(t, a("ala", 3, .7), OUT + .4, .3, .3); L = Lay(); x, y = xy(-168.977, 65.7875)[:2]; L.text((x + 24, y), "date line", IB, 34, CORAL, an="lm"); L.put(im, k * fade(t, IN, OUT + .4, .3, .3)); q = [xy(-169.0129, 65.7820)[:2], xy(-168.9539, 65.7586)[:2]]
    line(im, q, al, ss(t, a("ala", 3, .7), a("ala", 3, 1.5)), PAPER, 4); L = Lay(); L.text(((q[0][0] + q[1][0]) / 2 - 70, (q[0][1] + q[1][1]) / 2 + 62), "2.3 miles", IB, 42); L.put(im, al * ss(t, a("ala", 3, 1.1), a("ala", 3, 1.5))); return im
LAB = [("New York", 40.71, -74.0, a("gua", 0, .3), C1 - .1, "l", "9am (14:00 GMT)", 0), ("Guam", 13.45, 144.78, GUA, a("go", 0, 1.6), "b", "midnight (14:00 GMT)", 0), ("Mount Olive, North Carolina", 35.2, -78.07, a("pic", 0, .8), z("pic", d=.4), "b", "7pm (00:00 GMT)", 0), ("Puerto Rico", 18.35, -66.1, PUE, z("pue", d=.4), "b", "midnight (04:00 GMT)", 0),
       ("New York", 40.71, -74.0, a("nyc", 0, .8), NYC - .05, "r", "nearly midnight", 0), ("New York", 40.71, -74.0, NYC, z("aul", d=.4), "r", "midnight (05:00 GMT)", 0), ("Chicago", 41.88, -87.63, CHI, IDA + .4, "l", "midnight (06:00 GMT)", 0), ("Idaho", 43.66, -116.69, IDA, z("wes", 1, .7), "b", "midnight (07:00 GMT)", 0), ("Los Angeles", 34.05, -118.24, LAX, z("wes", d=.5), "b", "midnight (08:00 GMT)", 0),
       ("Honolulu, Hawaii", 21.31, -157.86, HAW, a("sam", 0, 1.0), "b", "midnight (10:00 GMT)", 0), ("American Samoa", -14.28, -170.7, SAM, z("sam", d=.4), "b", "midnight (11:00 GMT)", 0)]
HEAD = [(GUA, a("go", 0, -.05), "Guam: 15 hours ahead"), (a("go"), a("pic", 0, -.05), "21 hours of midnights"), (a("pic"), a("pue", 0, -.05), "The pickle drop"), (a("pue"), a("nyc", 0, -.05), "Puerto Rico: out with the old"), (a("nyc"), NYC, "New York: the ball drop"), (a("wes"), IDA - .1, "Chicago"), (IDA, a("wes", 2, -.05), "Idaho: the potato drop"), (a("wes", 2), a("ala", 0, -.05), "Los Angeles"), (a("ala"), OUT + .2, "Alaska: the view of tomorrow"), (OUT + .3, a("sam", 0, -.05), "Hawaii"), (a("sam"), a("ask", 0, -.05), "The last American midnight")]
def hook(im, al, y=0): L = Lay(); L.text((540, 300 + y), "America's New Year", GL, 98); L.text((540, 430 + y), "starts at 9am", GL, 138, GOLD); L.text((540, 546 + y), "on New Year's Eve, New York time", IB, 40, STONE); L.put(im, al, 13); return im
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, S.END - .3, S.END)); hook(im, 1 - ss(t, C1 - .35, C1 - .05), 14)
    for p, q, g in HEAD: L = Lay(); L.text((540, 284), g, GL, 58, GOLD); L.put(im, fade(t, p, q, .3, .25))
    al = fade(t, C1 + .1, a("ask", 0, .1), .35, .35) * (1 - fade(t, TUNE - .35, a("wes", 0, -.05), .3, .3)); h = S.clock(t); m = int(h * 60 + .3); m = m // 10 * 10; n = (m - 300) % 1440; g = n // 60; L = Lay(); digits(L, f"{(g + 11) % 12 + 1}:{n % 60:02d}", 540, 396, ("am" if g < 12 else "pm") + " in New York", f"{m // 60 % 24:02d}:{m % 60:02d} GMT, {'31 December' if m < 1440 else '1 January'}", 140); L.put(im, al)
    L = Lay(); L.text((540, 268), "Now playing in Times Square", IB, 40, STONE); L.text((540, 376), "Auld Lang", GL, 140); L.text((540, 508), "Syne", GL, 140, GOLD); L.put(im, fade(t, TUNE, a("wes", 0, -.05), .3, .3), 13)
    L = Lay(); L.text((540, 318), "Which midnight", GL, 116); L.text((540, 440), "is yours?", GL, 116, GOLD); L.put(im, fade(t, a("ask", 0, .3), S.END + .1, .35, .35), 13)
def world(t):
    im, xy, R, cy = S.world(t); im = shade(im, max(ss(R, 600, 900), .95), ss(t, C1 - .3, C1 + .2))
    for lo, la, p, q, k in ((144.78, 13.45, GUA, C2 - .3, .8), (-78.07, 35.2, PIC, z("pic", d=.5), .8), (-66.3, 18.25, PUE, z("pue", d=.5), .7), (-157.9, 21.3, HAW, a("sam", 0, 1.0), .7), (-170.7, -14.28, SAM, z("sam", d=.5), .9)): im = beacon(im, xy, lo, la, t - p, fade(t, p, q, .25, .5), k) if p < t < q else im
    p = xy(-74, 40.71); im = shows(im, [fire.show(p[0], p[1] - 20, t, NYC + .1, 9, 150, 6, .42, .8)] if NYC - 1 < t < z("aul") else [], (540, cy, R))
    for n, la, lo, p, q, sd, sub, lf in LAB: label(im, xy, t, n, la, lo, p, q, sd, sub, lf)
    return im
def frame(t):
    if t >= S.END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    v = ss(t, IN, IN + .55) * (1 - ss(t, OUT, OUT + .55)); im = None if v > .999 else world(t); c = closeup(t) if v > .001 else None; im = c if im is None else im if c is None else Image.blend(im, c, v)
    head(im, t); caps(im, t, S); return finish(im, t, S)
def cover():
    S.lit(0); im, xy = E.earth(3., -97, 39, 1060, 13.9, 1130, None); im = shade(im, 1); hook(im, 1, 40); L = Lay(); L.text((540, 1500), "warmsector.com", IB, 40, STONE); L.put(im, 1); return im.convert("RGB")
if __name__ == "__main__": main(S, frame, cover, sys.argv)
