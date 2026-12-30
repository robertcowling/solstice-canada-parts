"""'The world's weirdest New Years': six real customs, one turn of the globe, following midnight west. py weird.py still OUT t t | cover OUT.jpg | chunk i n out.mp4. insets.py lays the moving pictures on this PC. Timed by voice/marks.json."""
import os, sys
if __name__ == "__main__": sys.modules["weird"] = sys.modules["__main__"]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.abspath(HERE + "/../new-year-kit"))
import script; from kit import *; pil = lambda q: Image.fromarray(np.clip(q, 0, 255).astype(np.uint8)).convert("RGBA")
K = script.marks(); a = lambda n, i=0, d=0.: K[n][i][0] + d; z = lambda n, i=-1, d=0.: K[n][i][1] + d
C1 = a("oga", 0, -.45); OGA, DEN, URN, ALL, TAL, EAS = a("oga", 0, 1.15), a("den", 0, .75), a("urn", 0, .8), a("all", 0, .8), a("tal", 0, 1.0), a("eas", 0, 1.2); GO = lambda n: z(n, d=-.25)
clock = [(0, 23.2), (C1 - .3, 23.9), (C1 + .25, 12.6), (OGA, 15.0), (z("oga"), 15.03), (DEN, 23.0), (z("den"), 23.01), (URN, 23.02), (z("urn"), 23.03), (ALL, 24.0), (z("all"), 24.03), (TAL, 27.0), (z("tal"), 27.03), (EAS, 29.0), (z("eas"), 29.03), (K["dur"], 30.0)]
_p = PchipInterpolator(*np.array(clock).T); _x = np.arange(C1 + .3, K["dur"], 1 / 60); _h = _p(_x); reach = lambda h: C1 - .2 if h < 14.9 else float(_x[min(int(np.searchsorted(_h, h - 1e-3)), len(_x) - 1)]) if h < 29.9 else 999.
at = lambda lo, la, R, x=250: lo + math.degrees(math.asin((540 - x) / (R * math.cos(math.radians(la)))))                                            # the camera that puts a place at x, left of the picture card
PL = dict(oga=(139.85, 39.89, 1650, "JPN"), den=(12.57, 55.68, 2300, "DNK"), urn=(9.28, 47.32, 2700, "CHE"), all=(-2.25, 54.90, 2800, "GBR"), tal=(-71.66, -35.43, 1350, "CHL"), eas=(-66.99, 44.91, 2150, "USA")); T0 = dict(oga=OGA, den=DEN, urn=URN, all=ALL, tal=TAL, eas=EAS)
def stop(n, x0=300): lo, la, R, _ = PL[n]; return [(T0[n] - .1, at(lo, la, R, x0), la - .8, R, 1010), (T0[n] + 1.6, at(lo, la, R * 1.03), la - .8, R * 1.03, 1010), (GO(n), at(lo, la, R * 1.08), la - .8, R * 1.08, 1010)]
mid = lambda n, m, *k: ((GO(n) + T0[m]) / 2 - .05, *k)
S = Film("europe", script, clock, [[(0, 4.8, 54.5, 3300, 1070), (C1 + .5, 4.4, 54.5, 3480, 1070)], [(C1 - .5, 172, 37, 1150, 1010)] + stop("oga") + [mid("oga", "den", 78, 48, 1150, 1010)] + stop("den") + stop("urn") + stop("all") + [mid("all", "tal", -34, 12, 850, 1010)] + stop("tal") + [mid("tal", "eas", -66, 4, 900, 1010)] + stop("eas") + [(a("ask", 0, 1.3), -52, 22, 640, 1130), (K["dur"], -58, 22, 660, 1130)]], reach, cuts=[C1]); S.lines = 1e9
G = dict(np.load(HERE + "/data/lands.npz")); LAND = {k: np.split(G[k + "_p"], np.cumsum(G[k + "_n"])[:-1]) for k in ("JPN", "DNK", "CHE", "GBR", "IRL", "CHL", "USA")}
def country(im, xy, keys, al, dim=.80):                                                                      # the country whose midnight it is: its edge lit, its neighbours standing back
    if al < .01: return im
    q = []
    for g in (g for k in keys for g in LAND[k]):
        v = np.array([xy(float(p[0]), float(p[1])) for p in g[:: max(1, len(g) // 1500)]], np.float32)
        if v[:, 2].min() > .05: q.append(np.round(v[:, :2] * 16).astype(np.int32))
    if not q: return im
    m, c = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); cv2.fillPoly(m, q, 255, cv2.LINE_AA, 4); cv2.polylines(c, q, True, 255, 3, cv2.LINE_AA, 4); m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2)[..., None]; g = cv2.GaussianBlur(c.astype(np.float32) / 255, (0, 0), 9)[..., None]; c = c.astype(np.float32)[..., None] / 255
    b = np.asarray(im.convert("RGB"), np.float32); o = b * (m * 1.14 + (1 - m) * dim) + m * np.array([9, 7, 6], np.float32); o = o + g * .85 * np.array(GOLD, np.float32) * (1 - m * .5); o = o * (1 - c * .85) + np.array((255, 226, 172), np.float32) * c * .85; return pil(b * (1 - al) + o * al)
LAB = dict(oga=("Oga, Japan", "midnight"), den=("Copenhagen", "midnight"), urn=("Urnäsch", "midnight"), all=("Allendale", "midnight"), tal=("Talca, Chile", "midnight"), eas=("Eastport", "midnight"))
HEAD = dict(oga=("Ogres at the door", "Oga, Japan", ""), den=("The midnight jump", "Denmark", ""), urn=("The forest men", "Urnäsch, Switzerland", "and again on 13 January"), all=("The burning barrels", "Allendale, UK", ""), tal=("The open cemetery", "Talca, Chile", ""), eas=("The sardine kiss", "Eastport, Maine", "")); NX = dict(oga="den", den="urn", urn="all", all="tal", tal="eas", eas="ask")
def hook(im, al):
    L = Lay()
    for s, y, q, c in (("The world's", 294, 104, PAPER), ("weirdest", 412, 170, GOLD), ("New Years", 542, 126, PAPER)): L.text((540, y), s, GL, q, c)
    L.put(im, al, 13); return im
def head(im, t):
    L = Lay(); L.text((540, 214), "warmsector.com", IB, 32, STONE); L.put(im, 1 - ss(t, S.END - .3, S.END)); hook(im, 1 - ss(t, C1 - .15, C1 + .15))
    for n, (g, p, d) in HEAD.items(): L = Lay(); L.text((540, 296), g, GL, 92, GOLD); L.text((540, 382), p, GL, 54); L.text((540, 438), d, IB, 34, STONE); L.put(im, fade(t, a(n, 0, .1), z(n, d=.5), .35, .3), 13)
    m = int(S.clock(t) * 60 + .3); at_ = any(T0[n] <= t < z(n, d=.3) for n in T0); m = m if at_ and m % 60 < 3 else m // 10 * 10; m = m // 60 * 60 if at_ else m                      # the clock runs with the globe and stops on the hour
    L = Lay(); digits(L, f"{m // 60 % 24:02d}:{m % 60:02d}", 540, 540, "GMT", "31 December" if m < 1440 else "1 January", 132); L.put(im, fade(t, C1 + .35, a("ask", 0, .15), .35, .35), 13)
    L = Lay(); L.text((540, 330), "Where will you be", GL, 108); L.text((540, 456), "at midnight?", GL, 128, GOLD); L.put(im, fade(t, a("ask", 0, .3), S.END + .1, .35, .35), 13)
def words(im, t):
    Q = N.cached("caps", lambda: [(s, *K[n][i]) for n, ph in script.LINES if n != "print" for i, s in enumerate(ph)])
    for i, (s, p, q) in enumerate(Q):
        e = min(q + .45, Q[i + 1][1] - .06) if i + 1 < len(Q) else q + .6
        if p - .08 <= t < e and t < S.END: L = Lay(); L.text((540, 1570), s, IB, 46 if F(IB, 46).getlength(s) < 880 else 40); L.put(im, ss(t, p - .08, p + .08))
def world(t):
    E.REGION[0] = "usa" if t > TAL + 1.5 else "europe"                                                           # the finer ground: changed over while only Chile is in the picture
    im, xy, R, cy = S.world(t); im = shade(im, max(ss(R, 600, 900), .95), 1)
    if t < C1 + .05: im = country(im, xy, ("GBR",), 1 - ss(t, C1 - .4, C1), .72)
    for n, (lo, la, _, k) in PL.items():
        p, q = T0[n], z(n, d=.15)
        if n == "all" and t < C1: p, q = -3., C1 - .1
        if p - .3 < t < q + .4: im = country(im, xy, (k,), fade(t, p - .25, q, .6, .5), .86) if t > C1 else im; im = beacon(im, xy, lo, la, max(t - p, 0), fade(t, p, q, .25, .4), .7 if t > C1 else .8)
        if t > C1: label(im, xy, t, LAB[n][0], la, lo, p, q, "b", LAB[n][1], 46 if n == "urn" else 0)
    label(im, xy, t, "Allendale", 54.90, -2.25, -2, C1 - .1, "b", "", 0) if t < C1 else None
    return im
def frame(t):
    if t >= S.END: return np.zeros((H, W, 3), np.uint8) + np.array(E.BG, np.uint8)
    im = world(t); head(im, t); words(im, t); return finish(im, t, S)
def cover(): im = world(0.); hook(im, 1); L = Lay(); L.text((250, 1500), "warmsector.com", IB, 40, STONE); L.put(im, 1); return im.convert("RGB")
if __name__ == "__main__": main(S, frame, cover, sys.argv)
