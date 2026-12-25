"""'One New Year party, two midnights': Europe's New Year, from Lapland to the Azores. py europe.py still OUT t t | cover OUT.jpg | chunk i n out.mp4. Timed by voice/marks.json."""
import os, sys
if __name__ == "__main__": sys.modules["europe"] = sys.modules["__main__"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.abspath(HERE + "/../new-year-kit"))
import script; from kit import *
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d
SWEEP = 2.5; IN, OUT = a("two") - .55, z("two", d=.75); T1, T2 = a("two", 1, .75), a("two", 4, -.15); BIG = a("one", 1, -.1); TUNE = z("vie", d=.55); LON = a("lon", 0, 1.0); AZO = a("azo", 0, .9)
clock = [(0, 5.5), (1.2, 13.5), (SWEEP, 21.6), (IN, 21.75), (T1 - .8, 21.93), (T1, 22.0), (a("two", 3, .5), 22.02), (T2 - .1, 23.0), (z("dan"), 23.04), (LON, 24.0), (z("ice"), 24.02), (AZO, 25.0), (K["dur"], 25.02)]
def zone(m): return T1 if m <= 22 else BIG if m <= 23 else LON if m <= 24 else AZO if m <= 25 else 999.
S = Film("europe", script, clock, [[(0, 9, 53.5, 1010, 1120), (z("hook"), 9.5, 54, 1030, 1120), (IN + .8, 20, 61, 1500, 1080), (OUT, 12, 53, 1000, 1080), (z("one"), 10, 52.5, 1010, 1080), (a("den", 0, .8), 10.5, 56.4, 2300, 1010), (z("den"), 10.5, 56.2, 2400, 1010), (a("ger", 0, .9), 10.4, 51.3, 2250, 1010), (z("ger"), 10.6, 51.2, 2350, 1010),
        (a("vie", 0, 1.1), 16.0, 48.3, 2500, 1010), (TUNE, 16.4, 48.2, 2700, 1010), (TUNE + 3.4, 19.0, 46.6, 2050, 1010), (a("dan", 2), 19.3, 46.4, 2000, 1010), (a("dan", 3, .9), 25.0, 45.6, 2300, 1010), (z("dan"), 25.6, 45.5, 2400, 1010), (a("lon", 0, 1.0), -2.4, 53.4, 2150, 1030), (z("lon", 0), -2.6, 53.8, 2200, 1030), (a("lon", 1, .9), -3.6, 56.0, 2350, 1030), (z("lon"), -3.6, 56.1, 2450, 1030),
        (a("ice", 0, 1.0), -18.7, 64.4, 2300, 1010), (z("ice"), -18.8, 64.4, 2450, 1010), (a("azo", 0, 1.3), -19.0, 41.0, 1500, 1040), (z("azo"), -20.0, 40.6, 1560, 1040), (a("ask", 0, 1.2), 6.5, 53.0, 900, 1130), (K["dur"], 6.5, 53.0, 930, 1130)]], zone, merge=22.)
S.lines = 1e9
DAN = np.array([(8.5, 47.95), (10, 48.4), (11.4, 48.77), (12.1, 49.02), (13.47, 48.57), (14.29, 48.31), (15.6, 48.4), (16.4, 48.22), (17.1, 48.14), (18.1, 47.75), (18.85, 47.82), (19.05, 47.5), (18.9, 46.6), (18.85, 45.9), (19, 45.5), (19.85, 45.25), (20.47, 44.82), (21.4, 44.8), (22.5, 44.6), (22.7, 44.2), (22.9, 43.99), (24, 43.75), (25.5, 43.65), (26, 43.88), (27.3, 44.15), (28, 44.35), (27.95, 45.25), (28.8, 45.3), (29.7, 45.2)])
def danube(im, xy, t):                                                                                      # the river itself lights up from its source to the Black Sea as the waltz plays
    al = fade(t, TUNE, z("dan", d=.7), .2, .6); f = ss(t, TUNE, TUNE + 5.2)
    if al <= 0: return
    from scipy.interpolate import CubicSpline
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(DAN, axis=0).T))]; k = np.linspace(0, u[-1] * max(f, .004), 300); c = PchipInterpolator(u, DAN)(k); P = [xy(lo, la)[:2] for lo, la in c]; line(im, P, al * .55, 1., (70, 130, 240), 20, 230); e = line(im, P, al, 1., (208, 230, 255), 7)
    L = Lay(); L.d.ellipse((e[0] - 12, e[1] - 12, e[0] + 12, e[1] + 12), fill=(240, 248, 255, 255)); L.put(im, al * (1 - ss(t, TUNE + 5.6, TUNE + 6.2)))
def closeup(t):
    u = (t - IN) / (OUT - IN); on = lambda T: ss(t, T, T + .9); ed = lambda T: math.exp(-max(t - T - .1, 0) / .7) * ss(t, T, T + .25) * .8; im, xy = CL.close(t, "tornio", 24.140, 65.844, .215 - .035 * ss(u, 0, 1), (on(T1), on(T2)), (ed(T1), ed(T2)), 1060); im = shade(im, 1)
    q, p = xy(24.158, 65.853), xy(24.122, 65.834); im = shows(im, [fire.show(q[0] + 20, q[1] - 30, t, a("two", 2, 1.0), 9, 170, 6, .40, .8), fire.show(p[0] - 20, p[1] - 10, t, T2 + .1, 12, 170, 5, .40, .8)], (540, 1060, 2000))
    label(im, xy, t, "Tornio, Finland", 65.8481, 24.1466, IN + .7, OUT, "r", "midnight (22:00 GMT)" if t >= T1 else "11:50pm", 40, col=GOLD if t >= T1 else STONE); label(im, xy, t, "Haparanda, Sweden", 65.8355, 24.1368, IN + 1.1, OUT, "l", "midnight (23:00 GMT)" if t >= T2 else "still 11pm" if t >= T1 else "10:50pm", 60, col=GOLD if t >= T2 else STONE); return im
LAB = [("Copenhagen", 55.68, 12.57, a("den", 0, .8), z("den", d=.35), "r", "midnight (23:00 GMT)"), ("Germany", 51.1, 10.3, a("ger", 0, .7), z("ger", d=.35), "b", "midnight (23:00 GMT)"), ("Vienna", 48.21, 16.37, a("vie", 0, .7), TUNE + 1.2, "b", "midnight (23:00 GMT)"), ("Danube delta, Romania", 45.1, 29.4, a("dan", 3, .8), z("dan", d=.5), "b", "1am (23:00 GMT)"),
       ("London", 51.51, -.13, LON, z("lon", 0, .5), "b", "midnight (00:00 GMT)"), ("Edinburgh", 55.95, -3.19, a("lon", 1, .3), z("lon", d=.4), "r", "midnight (00:00 GMT)"), ("Reykjavik", 64.14, -21.9, a("ice", 0, .8), z("ice", d=.4), "b", "midnight (00:00 GMT)"), ("The Azores", 38.5, -28.0, AZO, z("azo", d=.4), "b", "midnight (01:00 GMT)"), ("Lisbon", 38.72, -9.14, a("azo", 1, .5), z("azo", d=.4), "b", "1am")]
#        from                 to                  gold line
HEAD = [(BIG - .2, a("den", 0, -.05), "One midnight, half a continent"), (a("den"), a("ger", 0, -.05), "Denmark: jump off the sofa"), (a("ger"), a("vie", 0, -.05), "Germany: Dinner for One, 1963"), (a("vie"), TUNE - .05, "Vienna: midnight on the radio"), (a("dan", 1, -.1), a("dan", 3, -.05), "The Danube: ten countries"), (a("dan", 3), a("lon", 0, -.05), "Same river, an hour ahead"), (a("lon"), a("lon", 1, -.05), "London"), (a("lon", 1), a("ice", 0, -.05), "Scotland: an extra day off"), (a("ice"), a("azo", 0, -.05), "Iceland: early by the sun"), (a("azo"), a("ask", 0, -.05), "The Azores: last in Europe")]
def hook(im, al, y=0): L = Lay(); L.text((540, 300 + y), "One New Year party.", GL, 94); L.text((540, 424 + y), "Two midnights.", GL, 130, GOLD); L.put(im, al, 13); return im
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, S.END - .3, S.END)); hook(im, 1 - ss(t, IN - .1, IN + .3), 20)
    for p, q, g in HEAD: L = Lay(); L.text((540, 284), g, GL, 58, GOLD); L.put(im, fade(t, p, q, .3, .25))
    L = Lay(); L.text((540, 284), "First midnight" if t < T2 else "Second midnight", GL, 58, GOLD); L.put(im, fade(t, T1, OUT, .3, .3))
    al = fade(t, IN + .3, a("ask", 0, .1), .35, .35) * (1 - fade(t, TUNE - .1, a("dan", 1, -.1), .3, .3)); h = S.clock(t); m = int(h * 60 + .3); m = m // 10 * 10 if m % 60 < 50 or t > T1 else m; L = Lay(); digits(L, f"{m // 60 % 24:02d}:{m % 60:02d}", 540, 396, "GMT", "31 December" if m < 1440 else "1 January"); L.put(im, al)
    L = Lay(); L.text((540, 268), "Now playing in Austria", IB, 40, STONE); L.text((540, 376), "The Blue", GL, 140); L.text((540, 508), "Danube", GL, 140, GOLD); L.put(im, fade(t, TUNE, a("dan", 1, -.1), .3, .3), 13)
    L = Lay(); L.text((540, 318), "Who would you take", GL, 100); L.text((540, 436), "to two midnights?", GL, 110, GOLD); L.put(im, fade(t, a("ask", 0, .15), S.END + .1, .35, .35), 13)
def world(t):
    im, xy, R, cy = S.world(t); im = shade(im, max(ss(R, 760, 1100), .95 * (1 - ss(t, IN - .2, IN + .4))), ss(t, IN, IN + .5))
    k = 1 - ss(t, IN - .1, IN + .3)
    if k > 0 and t > .7: im = beacon(im, xy, 24.15, 65.85, t - .7, ss(t, .7, 1.1) * k, .8); label(im, xy, t, "Lapland", 65.85, 24.15, 1.0, IN + .3, "a", "", 0, False, PAPER, 48)
    if t > a("ask"): im = beacon(im, xy, 24.15, 65.85, t - a("ask", 1), ss(t, a("ask", 1), a("ask", 1, .4)), .8)
    if t > AZO: im = beacon(im, xy, -27.0, 38.5, t - AZO, fade(t, AZO, z("azo", d=.6), .25, .6), 1.0)
    p = xy(-.13, 51.51); q = xy(16.37, 48.21); danube(im, xy, t); im = shows(im, [fire.show(p[0], p[1] - 20, t, LON + .1, 9, 150, 5, .42, .8)] if t < z("lon") else [], (540, cy, R))
    for n, la, lo, p, q, sd, sub in LAB: label(im, xy, t, n, la, lo, p, q, sd, sub)
    L = Lay(); x, y, _ = xy(-18.8, 65.0); L.text((x, y - 40), "10:29pm", GL, 118); L.text((x, y + 42), "by the sun", IB, 40, GOLD); L.put(im, fade(t, a("ice", 1, .3), z("ice", d=.45), .3, .35), 13); return im
def frame(t):
    if t >= S.END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    v = ss(t, IN, IN + .55) * (1 - ss(t, OUT, OUT + .55)); im = None if v > .999 else world(t); c = closeup(t) if v > .001 else None; im = c if im is None else im if c is None else Image.blend(im, c, v)
    head(im, t); caps(im, t, S); return finish(im, t, S)
def cover():
    E.REGION[0] = "europe"; S.lit(0); im, xy = E.earth(3., 9.5, 53.5, 1060, 21.6, 1130, None); im = shade(im, 1); im = beacon(im, xy, 24.15, 65.85, 1.4, 1, .9); label(im, xy, 50, "Lapland", 65.85, 24.15, 0, 99, "b", "", 0, False, PAPER, 56); hook(im, 1, 40); L = Lay(); L.text((540, 1500), "warmsector.com", IB, 40, STONE); L.put(im, 1); return im.convert("RGB")
if __name__ == "__main__": main(S, frame, cover, sys.argv)
