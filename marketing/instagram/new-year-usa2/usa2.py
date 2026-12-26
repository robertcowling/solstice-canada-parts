"""'America's New Year starts at 9am', version 2: the first film's one journey round the globe, with two full stops, the ball in Times Square and the real Diomedes. py usa2.py still OUT t t | cover OUT.jpg | chunk i n out.mp4. insets.py adds the small moving pictures on this PC. Timed by voice/marks.json."""
import os, sys
if __name__ == "__main__": sys.modules["usa2"] = sys.modules["__main__"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.abspath(HERE + "/../new-year-kit"))
import script, shots as P; from kit import *; pil = lambda q: Image.fromarray(np.clip(q, 0, 255).astype(np.uint8)).convert("RGBA"); ease = lambda t, *k: float(PchipInterpolator(*np.array(k, float).T)(min(max(t, k[0][0]), k[-1][0])))
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d
C1 = a("gua", 1, -.1); C2 = z("gua", d=.2); GUA = a("gua", 1, .5); PIC = a("pic", 0, 1.0); PUE = a("pue", 0, .9); NYC = z("nyc", d=1.05); TUNE = NYC + .3; TI, TO = a("nyc", 0, .75), z("aul", d=.35); CHI, IDA, LAX = a("wes", 0, .15), a("wes", 1, .45), a("wes", 2, .45); IN, OUT = a("ala", 0, .7), z("ala", d=.4); ALA = a("ala", 0, .15); HAW = a("haw", 0, .4); SAM = a("sam", 0, 1.2)
clock = [(0, -1.3), (1.4, .8), (2.2, 11.0), (z("hook", 1), 13.8), (a("gua", 0, .7), 14.0), (GUA, 14.002), (z("gua", d=-.5), 14.02), (C2, 17.0), (PIC, 24.0), (z("pic"), 24.03), (PUE, 28.0), (z("pue"), 28.05), (a("nyc", 1), 28.8), (NYC - .1, 28.98), (NYC, 29.0), (z("aul"), 29.05), (CHI, 30.0), (CHI + 1.0, 30.03), (IDA, 31.0), (z("wes", 1), 31.05), (LAX, 32.0), (z("wes"), 32.03), (ALA, 33.0), (z("ala"), 33.03), (HAW, 34.0), (z("haw"), 34.05), (SAM, 35.0), (K["dur"], 35.02)]
_p = PchipInterpolator(*np.array(clock).T); _x = np.arange(0, K["dur"], 1 / 60); _h = _p(_x); reach = lambda h: float(_x[min(int(np.searchsorted(_h, h - 1e-3)), len(_x) - 1)]) if h > 14 and h <= 35 else (C1 - .4 if h < 14 else GUA) if h <= 14 else 999.
S = Film("usa", script, clock, [[(0, -96.5, 38.6, 1270, 1150), (z("hook"), -96.5, 38.6, 1300, 1150), (C1 + .5, -96, 38.5, 1310, 1140)], [(C1 - .5, 166, 14, 800, 1050), (GUA, 164, 14, 830, 1050), (z("gua", d=-.6), 162, 14, 870, 1050), (C2 + .5, 140, 18, 800, 1050)],
        [(C2 - .5, -48, 31, 900, 1050), (a("pic", 0, 1.1), -70, 35.4, 2100, 1010), (z("pic"), -70.4, 35.3, 2300, 1010), (a("pue", 0, 1.4), -57.2, 20.5, 1750, 1030), (z("pue"), -57.4, 20.2, 1830, 1030), (a("nyc", 0, 1.1), -74.5, 41.0, 2150, 1080), (TUNE, -74.4, 41.2, 2350, 1080), (TO - .4, -76, 40.8, 1750, 1070), (a("wes", 0, .6), -89, 40.6, 1350, 1040), (z("wes", 0), -90, 40.6, 1350, 1040), (a("wes", 1, .7), -101.5, 41.8, 1350, 1040), (z("wes", 1), -102, 41.6, 1370, 1040), (a("wes", 2, .8), -104.6, 36.5, 1370, 1040), (z("wes"), -104.8, 36.4, 1400, 1040),
         (IN + .8, -150, 60, 1000, 1040), (OUT, -160, 40, 760, 1050), (a("haw", 0, 1.0), -157.5, 22.5, 1000, 1050), (z("haw"), -158, 21, 1000, 1050), (a("sam", 0, 1.3), -154.2, -12, 930, 1050), (z("sam"), -154.8, -12, 980, 1050), (a("ask", 0, 1.8), -122, 27, 700, 1120), (K["dur"], -118, 29, 720, 1120)]], reach, cuts=[C1, C2])
S.lines = 1e9
DB = np.load(P.D + "/diomede.npz")["b"]
def closeup(t):                                                                                             # the real islands. Russia is already gold; Alaska's side turns as midnight reaches it
    u = ss(t, IN - .6, OUT + .6); A, B = P.img("dio_wait.jpg"), P.img("dio_gold.jpg"); h, w = A.shape[:2]; q = .56 + .075 * u; cx, cy = 1000 + 20 * u, 1800; M = np.float32([[q, 0, W / 2 - cx * q], [0, q, 1040 - cy * q]]); wp = lambda p: cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT); xy = lambda lo, la: ((lo - DB[0]) / (DB[2] - DB[0]) * w * q + M[0, 2], (DB[3] - la) / (DB[3] - DB[1]) * h * q + M[1, 2], 1.)
    xl = xy(-168.977, 65.8)[0]; g = np.clip((xl - np.arange(W)) / 60 + .5, 0, 1); m = np.maximum(g, ss(t, IN + 1.0, IN + 2.2))[None, :, None].astype(np.float32); im = shade(pil(wp(A) * (1 - m) + wp(B) * m), 1., .6); see = a("ala", 2, .1); k = ss(t, IN + .8, IN + 1.8); L1 = [xy(-168.977, la)[:2] for la in np.linspace(65.7495, 65.826, 31)]
    for i in range(0, 30, 2): line(im, [L1[i], L1[i + 1]], .85 * k, 1., CORAL, 5)
    L = Lay(); L.text((L1[29][0] + 22, L1[29][1] + 14), "date line", IB, 34, CORAL, an="lm"); L.put(im, k); label(im, xy, t, "Little Diomede, Alaska", 65.7455, -168.922, IN + .7, OUT + .7, "b", "midnight (09:00 GMT)", 0, False); label(im, xy, t, "Big Diomede, Russia", 65.7455, -169.078, see, OUT + .7, "b", "9pm, 1 January", 0, False, CORAL)
    al = fade(t, a("ala", 3, .7), OUT + .7, .3, .3); v = [xy(-169.0129, 65.7820)[:2], xy(-168.9539, 65.7586)[:2]]; line(im, v, al, ss(t, a("ala", 3, .7), a("ala", 3, 1.5)), PAPER, 4); L = Lay(); L.text(((v[0][0] + v[1][0]) / 2 + 128, (v[0][1] + v[1][1]) / 2 - 52), "2.3 miles", IB, 42); L.put(im, al * ss(t, a("ala", 3, 1.1), a("ala", 3, 1.5))); return im
def square(t):                                                                                              # Times Square: one slow move, no cuts. Its real fall takes a minute; here, the last ten seconds
    y = ease(t, (TI - .5, 1180), (NYC - 7, 1420), (NYC - 3, 1880), (NYC - .4, 2272), (NYC, 2292), (NYC + .5, 2292)); w = max(t - NYC, 0); s = ss(t, TI - .5, NYC); k = ss(t, NYC - .1, NYC + 1.2); im = P.square(t * .55, (1188 - 96 * s, y + 40 - 150 * ss(t, NYC - 4, NYC + 1.5), .92 - .185 * ss(t, NYC - 5, NYC + 2.0)), y, 1., ss(t, NYC - .02, NYC + .25), k * .8, None)
    if w: im = P.confetti(im, t, NYC - .9, ss(w, 0, .5), .62)
    return shade(pil(im), .9, .5)
LAB = [("New York", 40.71, -74.0, a("gua", 0, -.05), C1 + .05, "l", "9am (14:00 GMT)", 0), ("Guam", 13.45, 144.78, GUA, C2 + .1, "b", "midnight (14:00 GMT)", 0), ("Mount Olive, NC", 35.2, -78.07, PIC - .1, z("pic", d=.4), "b", "7pm (00:00 GMT)", 0), ("Puerto Rico", 18.35, -66.1, PUE, z("pue", d=.4), "b", "midnight (04:00 GMT)", 0),
       ("Chicago", 41.88, -87.63, CHI, IDA + .4, "l", "midnight (06:00 GMT)", 0), ("Boise, Idaho", 43.62, -116.2, IDA, z("wes", 1, .7), "b", "midnight (07:00 GMT)", 0), ("Los Angeles", 34.05, -118.24, LAX, z("wes", d=.5), "b", "midnight (08:00 GMT)", 0),
       ("Honolulu, Hawaii", 21.31, -157.86, HAW, a("sam", 0, 1.0), "b", "midnight (10:00 GMT)", 0), ("American Samoa", -14.28, -170.7, SAM, z("sam", d=.4), "b", "midnight (11:00 GMT)", 0)]
HEAD = [(z("hook", d=.45), GUA - .1, "New Year's Eve in New York"), (GUA, a("pic", 0, -.05), "Guam: 15 hours ahead"), (a("pic"), a("pue", 0, -.05), "The pickle drop"), (a("pue"), a("nyc", 0, -.05), "Puerto Rico: out with the old"), (a("nyc"), NYC, "New York: the ball drop"), (a("wes"), IDA - .1, "Chicago"), (IDA, a("wes", 2, -.05), "Idaho: the potato drop"), (a("wes", 2), a("ala", 0, -.05), "Los Angeles"), (a("ala"), OUT + .2, "Alaska: the view of tomorrow"), (OUT + .3, a("sam", 0, -.05), "Hawaii"), (a("sam"), a("ask", 0, -.05), "The last American midnight")]
def hook(im, al, y=0, t=None): L = Lay(); L.text((540, 300 + y), "America's New Year", GL, 98); L.text((540, 430 + y), "starts at 9am", GL, 138, GOLD); L.put(im, al, 13); q = 1. if t is None else ss(t, a("hook", 2, -.05), a("hook", 2, .2)); L = Lay(); L.text((540, 566 + y), "9am where?", GL, 92); L.put(im, al * q, 13); return im
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, S.END - .3, S.END)); hook(im, 1 - ss(t, z("hook", d=.1), z("hook", d=.45)), 14, t)
    for p, q, g in HEAD: L = Lay(); L.text((540, 284), g, GL, 58, GOLD); L.put(im, fade(t, p, q, .3, .25))
    al = fade(t, z("hook", d=.45), a("ask", 0, .1), .35, .35) * (1 - fade(t, NYC + 1.1, a("wes", 0, .05), .3, .3)); h = S.clock(t); m = int(h * 60 + .3); m = m // 10 * 10; n = (m - 300) % 1440; g = n // 60; L = Lay(); T = TI <= t < a("wes", 0, -.4); left = math.ceil(NYC - t - 1e-6)
    if T and left > 0: digits(L, f"11:59:{60 - left:02d}", 540, 396, "pm", "New York", 150 if left > 3 else int(150 + 16 * math.exp(-(left - (NYC - t)) / .15)))
    elif T: digits(L, "12:00", 540, 396, "in New York", "05:00 GMT, 1 January", 150)
    else: digits(L, f"{(g + 11) % 12 + 1}:{n % 60:02d}", 540, 396, ("am" if g < 12 else "pm") + " in New York", f"{m // 60 % 24:02d}:{m % 60:02d} GMT, {'31 December' if m < 1440 else '1 January'}", 140)
    L.put(im, al)
    L = Lay(); L.text((540, 268), "Now playing in Times Square", IB, 40, STONE); L.text((540, 376), "Auld Lang", GL, 140); L.text((540, 508), "Syne", GL, 140, GOLD); L.put(im, fade(t, NYC + 1.1, a("wes", 0, -.05), .35, .3), 13)
    L = Lay(); L.text((540, 1668), "Animated from a photograph", IB, 26, STONE); L.put(im, .8 * fade(t, TI + .3, TO, .3, .3)); L = Lay(); L.text((540, 1668), "Real satellite picture, coloured", IB, 26, STONE); L.put(im, .8 * fade(t, IN + .5, OUT, .3, .3))
    L = Lay(); L.text((540, 318), "Which midnight", GL, 116); L.text((540, 440), "is yours?", GL, 116, GOLD); L.put(im, fade(t, a("ask", 0, .3), S.END + .1, .35, .35), 13)
Z48 = dict(np.load(P.D + "/usa48.npz"))                                                                    # read now, not after the pool forks
def usa(im, xy, al):                                                                                        # the country before anything else: its neighbours stand back, its own edge is lit
    if al < .01: return im
    q = [np.array([xy(*p)[:2] for p in g.tolist()], np.float32) for g in np.split(Z48["p"], np.cumsum(Z48["n"])[:-1])]; q = [np.round(g * 16).astype(np.int32) for g in q]; m, c = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); cv2.fillPoly(m, q, 255, cv2.LINE_AA, 4); cv2.polylines(c, q, True, 255, 3, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2)[..., None]; g = cv2.GaussianBlur(c.astype(np.float32) / 255, (0, 0), 9)[..., None]; c = c.astype(np.float32)[..., None] / 255; a = np.asarray(im.convert("RGB"), np.float32); o = a * (m * 1.16 + (1 - m) * .66) + m * np.array([9, 7, 6], np.float32); o = o + g * .9 * np.array(GOLD, np.float32) * (1 - m * .5); o = o * (1 - c * .85) + np.array((255, 226, 172), np.float32) * c * .85; return pil(a * (1 - al) + o * al)
def world(t):
    im, xy, R, cy = S.world(t); im = shade(im, max(ss(R, 600, 900), .95), ss(t, C1 - .3, C1 + .2)); im = usa(im, xy, 1 - ss(t, C1 - .45, C1 - .02))
    for lo, la, p, q, k in ((144.78, 13.45, GUA, C2, .8), (-78.07, 35.2, PIC, z("pic", d=.5), .8), (-66.3, 18.25, PUE, z("pue", d=.5), .7), (-157.9, 21.3, HAW, a("sam", 0, 1.0), .7), (-170.7, -14.28, SAM, z("sam", d=.5), .9)): im = beacon(im, xy, lo, la, t - p, fade(t, p, q, .25, .5), k) if p < t < q else im
    for n, la, lo, p, q, sd, sub, lf in LAB: label(im, xy, t, n, la, lo, p, q, sd, sub, lf)
    return im
def frame(t):
    if t >= S.END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    im = None
    for p, q, g, d in ((TI, TO, square, .8), (IN, OUT, closeup, .7)):                                        # the two stops, each a slow dissolve down and back up
        v = ss(t, p, p + d) * (1 - ss(t, q, q + d))
        if v > .001: c = g(t); im = c if v > .999 else Image.blend(world(t), c, v)
    if im is None: im = world(t)
    head(im, t); caps(im, t, S); return finish(im, t, S)
def cover():
    S.lit(0); im, xy = E.earth(0., -96.5, 38.6, 1270, -1.3, 1150, None); im = usa(shade(im, 1), xy, 1); hook(im, 1, 14); L = Lay(); L.text((540, 1500), "warmsector.com", IB, 40, STONE); L.put(im, 1); return im.convert("RGB")
if __name__ == "__main__": main(S, frame, cover, sys.argv)
