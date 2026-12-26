"""'America's New Year starts at 9am', version 2: the ball, the islands and the 9am riddle. py usa2.py still OUT t t | cover OUT.jpg | chunk i n out.mp4. Timed by voice/marks.json."""
import os, sys
if __name__ == "__main__": sys.modules["usa2"] = sys.modules["__main__"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.abspath(HERE + "/../new-year-kit"))
import script, shots as P; from kit import *
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d
H1 = z("hook", d=.18); C1 = a("gua", 1, -.35); C2 = z("go", d=.5); GUA = a("gua", 1, .5); G1, G2 = a("gua", 2, -.15), a("go", 0, .1); PIC = a("pic", 1, .5); PUE = a("pue", 0, .9); T1 = a("nyc", 0, -.25); MID = z("nyc", d=2.9); T2 = a("wes", 0, -.15); NYC = MID; TUNE = MID + .10
CHI, IDA, LAX = a("wes", 0, .15), a("wes", 1, .7), a("wes", 2, .5); IN, OUT = a("ala", 0, -.05), z("ala", d=.25); A1, A2 = a("ala", 1, -.1), a("ala", 3, -.12); ALA = a("ala", 0, .15); HAW = a("haw", 0, .4); SAM = a("sam", 0, 1.1); S1, S2 = z("sam", 0, .05), z("sam", d=.3)
clock = [(0, 13.997), (C1, 13.998), (GUA, 14.0), (a("go", 0, .4), 14.02), (C2 + .8, 23.2), (PIC, 24.0), (z("pic"), 24.03), (PUE, 28.0), (z("pue"), 28.05), (T1 + .5, 28.8), (MID - .1, 28.98), (MID, 29.0), (z("aul"), 29.05), (CHI, 30.0), (CHI + 1.0, 30.03), (IDA, 31.0), (z("wes", 1), 31.05), (LAX, 32.0), (z("wes"), 32.03), (ALA, 33.0), (z("ala"), 33.03), (HAW, 34.0), (z("haw"), 34.05), (SAM, 35.0), (K["dur"], 35.02)]
_p = PchipInterpolator(*np.array(clock).T); _x = np.arange(0, K["dur"], 1 / 60); _h = _p(_x); reach = lambda h: float(_x[min(int(np.searchsorted(_h, h - 1e-3)), len(_x) - 1)]) if h > 14 and h <= 35 else (C1 - .4 if h < 14 else GUA) if h <= 14 else 999.
S = Film("usa", script, clock, [[(0, -80, 38, 1100, 1100), (H1, -80, 38, 1180, 1100), (C1 + .5, -84, 38.5, 1080, 1100)], [(C1 - .5, 146, 15, 760, 1050), (G1 + .3, 144.4, 13.8, 1500, 1050), (a("go", 0, .3), 141, 16, 800, 1050), (C2 + .5, 92, 24, 640, 1050)],
        [(C2 - .5, -52, 32, 640, 1050), (a("pic", 0, .9), -78, 35.6, 2100, 1010), (z("pic"), -78, 35.5, 2350, 1010), (a("pue", 0, 1.1), -67.5, 21.5, 1700, 1010), (T1, -67.2, 21.0, 1850, 1010), (T2 - .5, -87, 40.4, 1300, 1040), (a("wes", 0, .6), -89, 40.6, 1350, 1040), (z("wes", 0), -90, 40.6, 1350, 1040), (a("wes", 1, 1.1), -108, 41.8, 1350, 1040), (z("wes", 1), -110, 41.6, 1350, 1040), (a("wes", 2, 1.0), -113, 37.0, 1350, 1040), (z("wes"), -114, 37.0, 1350, 1040),
         (OUT, -160, 40, 760, 1050), (a("haw", 0, 1.0), -157.5, 22.5, 1000, 1050), (z("haw"), -158, 21, 1000, 1050), (a("sam", 0, 1.1), -170, -11, 900, 1050), (S1 + .3, -170.4, -13, 1300, 1050), (a("ask", 0, 1.0), -122, 27, 700, 1120), (K["dur"], -118, 29, 720, 1120)]], reach, cuts=[C1, C2])
S.lines = 1e9; pil = lambda q: Image.fromarray(np.clip(q, 0, 255).astype(np.uint8)).convert("RGBA")
def ease(t, *k): return float(PchipInterpolator(*np.array(k, float).T)(min(max(t, k[0][0]), k[-1][0])))
# Times Square. morning: the ball at rest, a party nobody else has noticed. midnight: sixty seconds of falling told in ten
def morning(t):
    q = a("hook", 1, .15); return pil(P.square(t, (1092, 2085 - 6 * t, .715 + .010 * t + .10 * math.exp(-t / .22)), 1912, 0., 0., 0., q, .75))
def drop(t):
    y = ease(t, (T1, 880), (MID - 10.2, 900), (MID - 6, 1330), (MID - 3, 1760), (MID - .25, 2262), (MID, 2292), (MID + .12, 2286), (MID + .3, 2292)); u = ss(t, MID - 10, MID - .4); k = ss(t, MID - .3, MID + .9); w = max(t - MID, 0); x = 1188 - 70 * u; cy = y + ease(t, (T1, 0), (MID - 3, -30), (MID, -60), (MID + 6, -110)); zz = ease(t, (T1, .84), (MID - 4, 1.0), (MID - .1, .90), (MID + .8, .745), (T2, .70)) + .035 * math.exp(-w / .28) * (t >= MID)
    im = P.square(t, (x, cy, zz), y, 1., max(ss(t, MID - .02, MID + .10), .0), k * (.62 + .38 * math.exp(-w / 2.5)), MID - 1.5 if t >= MID else None, 1.)
    if t >= MID: im = P.rockets(im, [], None); im = im + 235 * math.exp(-w / .16)
    return pil(im)
def count(im, t):                                                                                           # ten to one, each second a beat
    u = MID - t
    if not 0 < u <= 10: return
    n = math.ceil(u - 1e-6); s = n - u; L = Lay(); k = 1 + .30 * math.exp(-s / .10); L.text((540, 470), str(n), GL, int((250 if n > 3 else 300) * k), GOLD if n > 3 else PAPER); L.put(im, min(s / .05, 1) * (1 - ss(s, .84, 1.)), 16, 2.6)
def guam(t): g, xy = P.push("guam", t - G1, 1.0, 1.10, 8, .5, .6); g = P.ripple(g, xy(0, .70)[1], t, 3.); return pil(P.rockets(g, fire.show(430, 905, t, G1 - .35, 4, 215, 8, .42) + fire.show(660, 860, t, G1 + 3.0, 12, 200, 6, .45), xy(0, .66)[1]))
def samoa(t): g, xy = P.push("samoa", t - S1, 1.02, 1.12, 7, .55, .30); return pil(P.rockets(g, fire.show(500, 960, t, S1 - .3, 9, 205, 8, .42), None))
DB = np.load(P.D + "/diomede.npz")["b"]
def above(t):
    u = (t - IN) / (OUT - IN); p = P.img("diomede.jpg"); h, w = p.shape[:2]; q = .585 + .10 * u; cx, cy = 985 + 40 * u, 1790 + 10 * u; M = np.float32([[q, 0, W / 2 - cx * q], [0, q, 1010 - cy * q]]); im = pil(cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)); xy = lambda lo, la: ((lo - DB[0]) / (DB[2] - DB[0]) * w * q + M[0, 2], (DB[3] - la) / (DB[3] - DB[1]) * h * q + M[1, 2], 1.)
    im = shade(im, .8, .5); L1 = [xy(-168.977, la)[:2] for la in np.linspace(65.738, 65.826, 31)]; k = ss(t, IN + .5, IN + 1.4) if t < A1 + .5 else 1.
    for i in range(0, 30, 2): line(im, [L1[i], L1[i + 1]], .85 * k, 1., CORAL, 5)
    x, y = L1[25]; L = Lay(); L.text((x + 22, y), "date line", IB, 34, CORAL, an="lm"); L.put(im, k); first = t < A2
    label(im, xy, t, "Little Diomede, Alaska", 65.7455, -168.925, IN + .35 if first else A2 - .4, OUT + .6, "b", "31 December", 0, False); label(im, xy, t, "Big Diomede, Russia", 65.7455, -169.075, A2 - .2, OUT + .6, "b", "1 January", 0, False, CORAL)
    al = fade(t, a("ala", 3, .5), OUT + .6, .3, .3); q = [xy(-169.0129, 65.7820)[:2], xy(-168.9539, 65.7586)[:2]]; line(im, q, al, ss(t, a("ala", 3, .5), a("ala", 3, 1.3)), PAPER, 5); L = Lay(); L.text(((q[0][0] + q[1][0]) / 2 + 130, (q[0][1] + q[1][1]) / 2 - 52), "2.3 miles", IB, 46); L.put(im, al * ss(t, a("ala", 3, .9), a("ala", 3, 1.3))); return im
def across(t):
    g, xy = P.push("horizon", t - A1, 1.0, 1.10, 5, .5, .47); im = shade(pil(P.ripple(g, xy(0, .485)[1], t, 4.)), .6, .5); f3 = lambda u, v: (*xy(u, v), 1.)
    label(im, f3, t, "Alaska", .478, .212, A1 + .25, A2 + .5, "b", "today", 24, False, GOLD, 56); label(im, f3, t, "Russia", .478, .725, a("ala", 2, -.1), A2 + .5, "b", "tomorrow", 24, False, CORAL, 56); return im
LAB = [("New York", 40.71, -74.0, H1 + .15, C1 + .1, "l", "9am (14:00 GMT)", 0), ("Guam", 13.45, 144.78, GUA, G1 + .2, "b", "midnight (14:00 GMT)", 0), ("Mount Olive, North Carolina", 35.2, -78.07, a("pic", 0, .8), z("pic", d=.4), "b", "7pm (00:00 GMT)", 0), ("Puerto Rico", 18.35, -66.1, PUE, z("pue", d=.3), "b", "midnight (04:00 GMT)", 0),
       ("Chicago", 41.88, -87.63, CHI, IDA + .4, "l", "midnight (06:00 GMT)", 0), ("Idaho", 43.66, -116.69, IDA, z("wes", 1, .7), "b", "midnight (07:00 GMT)", 0), ("Los Angeles", 34.05, -118.24, LAX, z("wes", d=.5), "b", "midnight (08:00 GMT)", 0), ("Honolulu, Hawaii", 21.31, -157.86, HAW, a("sam", 0, 1.0), "b", "midnight (10:00 GMT)", 0), ("American Samoa", -14.28, -170.7, SAM, S1 + .2, "b", "midnight (11:00 GMT)", 0)]
HEAD = [(H1 + .15, GUA - .1, "In New York, it's still"), (GUA, a("go", 0, -.05), "Midnight in Guam, USA"), (a("go"), a("pic", 0, -.05), "21 hours of midnights"), (a("pic"), a("pue", 0, -.05), "The pickle drop"), (a("pue"), T1, "Puerto Rico: out with the old"), (T1 + .15, MID, "New York: the ball drop"), (a("wes"), IDA - .1, "Chicago"), (IDA, a("wes", 2, -.05), "Idaho: the potato drop"), (a("wes", 2), IN - .1, "Los Angeles"), (IN + .1, OUT + .2, "The view of tomorrow"), (OUT + .3, a("sam", 0, -.05), "Hawaii"), (a("sam"), a("ask", 0, -.05), "The last American midnight")]
def hook(im, t, al=1., y=0):
    L = Lay(); L.text((540, 312 + y), "America's New Year", GL, 100); L.text((540, 446 + y), "starts at 9am", GL, 142, GOLD); L.put(im, al * (1 - .0 * t), 15, 2.8)
    q = ss(t, a("hook", 2, -.02), a("hook", 2, .12)); L = Lay(); L.text((540, 588 + y), "9am where?", GL, int(104 * (1 + .25 * (1 - q)))); L.put(im, al * q, 15, 2.8); return im
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, S.END - .3, S.END)); t < H1 + .2 and hook(im, t, 1 - ss(t, H1 - .12, H1 + .12))
    for p, q, g in HEAD: L = Lay(); L.text((540, 284), g, GL, 58, GOLD); L.put(im, fade(t, p, q, .25, .2))
    al = fade(t, H1 + .15, a("ask", 0, .1), .3, .35) * (1 - fade(t, T1 - .2, T2 + .1, .3, .3)); h = S.clock(t); m = int(h * 60 + .3); m = m // 10 * 10; n = (m - 300) % 1440; g = n // 60; L = Lay(); digits(L, f"{(g + 11) % 12 + 1}:{n % 60:02d}", 540, 396, ("am" if g < 12 else "pm") + " in New York", f"{m // 60 % 24:02d}:{m % 60:02d} GMT, {'31 December' if m < 1440 else '1 January'}", 140); L.put(im, al); count(im, t)
    L = Lay(); L.text((540, 268), "Now playing in Times Square", IB, 40, PAPER); L.text((540, 384), "Auld Lang Syne", GL, 128, GOLD); L.put(im, fade(t, MID + 1.0, T2 + .1, .3, .3), 15, 2.8)
    L = Lay(); L.text((540, 318), "Which midnight", GL, 116); L.text((540, 440), "is yours?", GL, 116, GOLD); L.put(im, fade(t, a("ask", 0, .1), S.END + .1, .25, .35), 13)
    L = Lay(); L.text((540, 1668), "Animated from a photograph", IB, 26, STONE); L.put(im, .85 * max(fade(t, T1 + .3, T2, .3, .3), fade(t, -.5, H1, .1, .1), fade(t, G1 + .2, G2, .3, .3), fade(t, S1 + .2, S2, .3, .3))); L = Lay(); L.text((540, 1668), "Real satellite picture, recoloured as night", IB, 26, STONE); L.put(im, .85 * max(fade(t, IN + .2, A1, .2, .1), fade(t, A2 + .1, OUT, .2, .2)))
def world(t):
    im, xy, R, cy = S.world(t); im = shade(im, max(ss(R, 600, 900), .95), ss(t, C1 - .3, C1 + .2))
    for lo, la, p, q, k in ((-74.0, 40.71, H1 + .1, C1, .8), (144.78, 13.45, GUA, C2 - .3, .8), (-78.07, 35.2, PIC, z("pic", d=.5), .8), (-66.3, 18.25, PUE, z("pue", d=.5), .7), (-157.9, 21.3, HAW, a("sam", 0, 1.0), .7), (-170.7, -14.28, SAM, z("sam", d=.5), .9)): im = beacon(im, xy, lo, la, t - p, fade(t, p, q, .25, .5), k) if p < t < q else im
    for n, la, lo, p, q, sd, sub, lf in LAB: label(im, xy, t, n, la, lo, p, q, sd, sub, lf)
    return drops(im, t, xy)
def neon(im, x, y, s, kind, al, t, sw=0.):
    """a pickle or a potato in neon tube, hung on a wire"""
    if al < .01: return im
    u = np.linspace(0, 2 * np.pi, 120); PK = kind == "pickle"; col = (128, 255, 120) if PK else (255, 190, 104)
    if PK: px = 34 * np.sign(np.cos(u)) * np.abs(np.cos(u)) ** .8 + 3.2 * np.sin(u * 11); py = 100 * np.sin(u); px = px + 15 * (py / 100) ** 2 - 6; D = [(-10, -52), (12, -30), (-14, -6), (8, 14), (-8, 40), (16, 58), (4, -72)]
    else: R_ = 1 + .05 * np.cos(2 * u + .5) + .045 * np.sin(3 * u + .4) + .02 * np.sin(5 * u); px = 104 * R_ * np.cos(u); py = 62 * R_ * np.sin(u) + .12 * px; D = [(-40, -14), (-8, 18), (30, -20), (46, 14), (-20, -34)]
    c, q = math.cos(sw), math.sin(sw); T = lambda P: np.stack([x + s * (P[:, 0] * c - P[:, 1] * q), y + s * (P[:, 0] * q + P[:, 1] * c)], 1); O = np.zeros((H, W), np.uint8); I = np.zeros((H, W), np.uint8); P_ = T(np.stack([px, py], 1)); cv2.fillPoly(I, [np.round(P_).astype(np.int32)], 255); cv2.polylines(O, [np.round(P_ * 16).astype(np.int32)], True, 255, int(7 * s), cv2.LINE_AA, 4)
    for d in T(np.array(D, float)): cv2.ellipse(O, (int(d[0]), int(d[1])), (int(7 * s), int(3 * s)), 20, 0, 360, 255, -1, cv2.LINE_AA)
    top = P_[np.argmin(P_[:, 1])]; w = np.zeros((H, W), np.uint8); cv2.line(w, (int(x), 500), (int(top[0]), int(top[1])), 255, 3, cv2.LINE_AA); fl = .94 + .06 * math.sin(t * 23); o = O.astype(np.float32) / 255; sm = cv2.resize(o, (W // 4, H // 4), interpolation=cv2.INTER_AREA); g = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3) * 1.1 + cv2.GaussianBlur(sm, (0, 0), 14) * 1.6, (W, H)); a_ = np.asarray(im.convert("RGB"), np.float32); wy = np.clip((np.arange(H) - 500) / 160, 0, 1)[:, None].astype(np.float32)
    k = (I.astype(np.float32) / 255 * .62 * al)[..., None]; a_ = a_ * (1 - k) + np.array(col, np.float32) * .10 * k; C = np.array(col, np.float32); a_ += (w.astype(np.float32) / 255 * .45 * wy * al)[..., None] * C * .8 + g[..., None] * C * .8 * al * fl; o = (o * al)[..., None]; a_ = a_ * (1 - o) + (C * .45 + 255 * .55) * o; return pil(a_)
def drops(im, t, xy):
    p0, p1 = a("pic", 0, .9), a("pic", 2, .55); im = neon(im, xy(-78.07, 35.2)[0], xy(-78.07, 35.2)[1] + ease(t, (p0, -600), (p1, -172), (p1 + .12, -180), (p1 + .3, -172)), 1.35, "pickle", fade(t, a("pic", 1, -.1), a("pue", 0, -.05), .3, .3), t, .10 * math.sin(t * 2.2) * (1 - ss(t, p1 - .2, p1 + .5)))
    p1 = z("wes", 1, -.05); px, py = xy(-116.69, 43.66)[:2]; return neon(im, px, py + ease(t, (IDA - .3, -440), (p1, -120), (p1 + .12, -128), (p1 + .3, -120)), 1.25, "potato", fade(t, IDA, a("wes", 2, .15), .25, .3), t, .08 * math.sin(t * 2.2))
def night(im): return shade(im, .85, .6)
SHOT = [(-9, H1, .22, lambda t: shade(morning(t), 1., .35)), (H1, G1, .36, world), (G1, G2, .36, lambda t: night(guam(t))), (G2, T1, .30, world), (T1, T2, .40, lambda t: shade(drop(t), .75, .25)), (T2, IN, .40, world), (IN, A1, .36, above), (A1, A2, .36, across), (A2, OUT, .40, above), (OUT, S1, .36, world), (S1, S2, .40, lambda t: night(samoa(t))), (S2, 1e9, .4, world)]      # start, end, length of the dissolve out
def picture(t):
    for i, (p, q, d, g) in enumerate(SHOT):
        if p <= t < q:
            for j, e, dd in ((i - 1, p, SHOT[i - 1][2]), (i + 1, q, d)):
                if 0 <= j < len(SHOT) and abs(t - e) < dd / 2: u = ss(t, e - dd / 2, e + dd / 2); A, B = (SHOT[j][3](t), g(t)) if j < i else (g(t), SHOT[j][3](t)); return Image.blend(A, B, u)
            return g(t)
def frame(t):
    if t >= S.END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    im = picture(t); head(im, t); caps(im, t, S); return finish(im, t, S)
def cover():
    q = 0.; im = pil(P.square(q + 5.6, (1092, 2030, .735), 1912, 0., 0., 0., q, .42)); im = shade(im, 1., .3); hook(im, 99, 1., 30); L = Lay(); L.text((540, 262), "warmsector.com", IB, 36, PAPER); L.put(im, 1); return im.convert("RGB")
if __name__ == "__main__": main(S, frame, cover, sys.argv)
