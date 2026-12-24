"""film.py: "London is further north than Calgary." The globe part, 0 to 39.2 s, timed to data/marks.json and data/words.json.
py film.py --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); P = json.load(open(f"{HERE}/data/facts.json"))["places"]; D = P["Calgary"][1] - P["London"][1]
DEC = {k: v[0] for k, v in json.load(open(f"{HERE}/data/facts.json"))["december_1991_2020_era5"].items()}; END = M["same_end"] + .12; GOLD, PAPER, COLD, WARM = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120); LA, LO = P["London"]; P["Shetland"] = P["Lerwick"]
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
T_GO, LAND = word("slide") - .12, M["land_end"] - .32; T_E, T_PR, T_SH, T_NW = M["edinburgh"] - .1, word("peace") - .1, M["shetland"] + .05, word("northwest") - .15; T_B, T_C, T_D, T_S = M["other"] - .12, M["why"] - .16, M["rockies"] - .2, M["same"] - .22
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def path(keys, t):
    """One smooth move through the keys, without stopping at each."""
    from scipy.interpolate import PchipInterpolator
    k = np.array(keys, float); return tuple(PchipInterpolator(k[:, 0], k[:, 1:])(min(max(t, k[0, 0]), k[-1, 0])))
# ---------- words
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.8):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; dark = False; k = s1[q][..., None] * a * (.92 if dark else 1); r *= 1 - k; r += k * (A(246, 250, 255) if dark else A(8, 18, 44) * .8); m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def strokes(im, L, blur=0., gain=1.):
    """L: (points, alphas, width, colour) in screen pixels, drawn at twice the size, added as light."""
    lay = np.zeros((H * 2, W * 2, 3), np.uint8)
    for pts, al, w, c in L:
        for (x0, y0), (x1, y1), a in zip(pts, pts[1:], al):
            if a > .01 and -300 < x0 < W + 300 and -300 < x1 < W + 300 and -300 < y0 < H + 300: cv2.line(lay, (int(x0 * 32), int(y0 * 32)), (int(x1 * 32), int(y1 * 32)), tuple(int(v * min(a, 1)) for v in c), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
    l = cv2.resize(lay, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain; g = l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.7 if blur else 0); im[:] = im + g * (1 - im / 300).clip(.15, 1)
def seg(cam, la, a, b, n=120, up=0.):
    o = []; cur = []
    for lo in np.linspace(a, b, n):
        x, y, v = cam.project(la, lo, up)
        if v: cur.append((x, y))
        elif cur: o.append(cur); cur = []
    return o + ([cur] if cur else [])
def dot(im, x, y, r, col, a):
    if a <= .01 or not (-r * 7 < x < W + r * 7 and -r * 7 < y < H + r * 7): return
    Y, X = np.ogrid[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]; d = np.hypot(X + .5 - x, Y + .5 - y); s = im[max(0, int(y - r * 7)):min(H, int(y + r * 7)), max(0, int(x - r * 7)):min(W, int(x + r * 7))]
    if s.size == 0: return
    s *= 1 - (np.exp(-(d / (r * 2.1)) ** 2) * .45 * a)[..., None]; s += (np.exp(-(d / (r * 2.4)) ** 2) * .45 * a)[..., None] * A(*col); k = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * A(*col); k = (np.clip(r * .45 - d + .5, 0, 1) * a)[..., None]; s *= 1 - k; s += k * 255
def place(im, cam, la, lo, name, side, col, a, sub=None, size=44, dx=26, dy=0, r=9):
    x, y, v = cam.project(la, lo)
    if not v or a <= .01: return
    dot(im, x, y, r, col, a); s = 1 if side == "l" else -1; text(im, (x + dx * s, y + dy), name, size, col, a, side, sh=.95)
    if sub: text(im, (x + dx * s, y + dy + size * 1.02), sub, int(size * .96), col, a, side, sh=.95)
def near_end(b):
    """True when the sentence is one or two words from finishing: keep them together."""
    n = [w for w in WORDS if w[0] >= b - .01][:2]; return any(re.search(r"[.?]$", w[2]) for w in n)
def phrases():
    o, cur = [], []
    for a, b, w in WORDS:
        cur.append((a, b, w))
        if re.search(r"[.?,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 5 and len(cur) + 0 and not near_end(b): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p)) for i, p in enumerate(o)]
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["send"] - .1, M["send_end"] + .3), (M["url"] - .2, 99)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54 if font("Inter-Bold", 54).getlength(s) < 960 else 48, PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
# ---------- moves
def deg(v): return f"{v:+d}°C".replace("-", "\u2212").replace("+0", "0").replace("\u22120", "0")
def title(im, L, a, y=300, size=122, step=116, sh=.8):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def line(im, cam, la, a, a0=-180., a1=180., w=2.2, blur=5):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, (244, 190, 112)) for q in seg(cam, la, a0, a1, 420)], blur, a)
def ring(im, x, y, r, w, a, col=(1, .86, .56)):
    if a <= .01: return
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r) / w) ** 2) * a)[..., None].astype(f) * A(*col)
def big(im, name, v, a, b):
    """The same heading as the other latitude films: the place, then its December average."""
    text(im, (W / 2, 292), name, 84, PAPER, a, face="Gloock-Regular", sh=.9)
    if v is not None: text(im, (W / 2, 428), deg(round(v)), 150, WARM if v > 0 else COLD, b * a, sh=.9); text(im, (W / 2, 530), "December average", 32, PAPER, b * a, sh=.9)
def slide(t): u = ez(t, T_GO, LAND); v = min(max((t - T_GO) / (LAND - T_GO), 0), 1); v = v * v * (3 - 2 * v); return D * (.45 * u + .55 * v)
CAM = [(0, 51, -57, 1.80, 1235, 0), (M["hook_end"], 51, -55.5, 1.70, 1225, 0), (T_GO + .9, 50.5, -14, 1.12, 1190, 13), (T_GO + 2.3, 51.4, -1, .82, 1190, 18), (LAND, 51.9, 0, .52, 1190, 21), (T_E - .1, 52.4, 0, .43, 1190, 21), (T_PR, 55.8, .6, .40, 1190, 21), (T_SH + .1, 56.2, .6, .40, 1190, 21), (T_NW - .1, 59.2, 0, .42, 1190, 21), (T_B + .4, 59.0, 0, .47, 1190, 21)]
def shotA(t):
    lat, off, dist, cy, tilt = path(CAM, t); s = slide(t); cam = G.Cam(lat, LO + s + off, dist, 42, cy, tilt); hit = t - LAND; trip = ez(t, T_GO - .1, T_GO + .5) * (1 - ez(t, LAND - .3, LAND + .5)); out = ez(t, M["slide"] - .1, M["slide"] + .7); im = G.earth(t, cam, s, 0., 0., outline=out)
    if t < M["slide"] + 1.4: line(im, cam, LA, 1 - ez(t, T_GO - .1, T_GO + .5), LO + (P["Calgary"][1] + 3 - LO) * ez(t, -.35, 2.3), LO, 3.0, 7)
    line(im, cam, LA, (.72 - .3 * trip) * ez(t, M["slide"], T_GO + .3) * (1 - .8 * ez(t, T_E, T_E + .6)))
    if trip > .01:                                            # a bright wake, so the eye never loses Britain
        tail = min(-s, 46.); pts, al = [], []
        for q in np.linspace(1, 0, 60): x, y, v = cam.project(LA, LO + s + 1.5 + tail * q); pts.append((x, y)); al.append((1 - q) ** 1.6 * v * trip)
        strokes(im, [(pts, al, 7.0, (255, 196, 112)), (pts, al, 2.6, (255, 244, 214))], 9, 1.)
    if 0 < hit < 1.3: x, y, _ = cam.project(54.2, -2.6 + s); ring(im, x, y, 60 + 430 * hit ** .6, 26 + 60 * hit, 70 * (1 - ez(hit, 0, 1.2)), (1, .80, .56))
    # the Canadian side first, so Britain's names sit on top
    x, y, v = cam.project(*P["Calgary"]); q = max(win(t, -1, T_GO + .4), win(t, LAND - .9, T_E + .25)); place(im, cam, *P["Calgary"], "Calgary", "l", COLD, q, sub=f"{deg(round(DEC['Calgary']))} \u00b7 51.1°N" if t < T_GO + 1 else None, dx=-46 if t < T_GO + 1 else 26, dy=62 if t < T_GO + 1 else 46, size=42)
    place(im, cam, *P["PeaceRiver"], "Peace River", "l", COLD, win(t, T_PR, T_SH + .5), dx=26, dy=46, size=42)
    q = win(t, T_NW, T_B + .5)
    if q > .01: strokes(im, [(p, [.9] * len(p), 2.0, COLD) for p in seg(cam, 60, -122, -108, 40)], 4, .8 * q); x, y, _ = cam.project(60, -108.6); text(im, (min(x, W - 150), y + 34), "60°N", 38, COLD, q, "r")
    r0 = 34 + 4 * math.sin(t * 5)
    for nm, c, t0, t1 in (("London", "London", -1, T_E + .3), ("Edinburgh", "Edinburgh", T_E, T_SH + .45), ("Shetland", "Lerwick", T_SH + .05, T_B + .5)):
        k = win(t, t0, t1); x, y, v = cam.project(P[c][0], P[c][1] + s)
        if k > .01 and v: dot(im, x, y, 9, GOLD, k); ring(im, x, y, r0, 3.2, 150 * k * out); text(im, (x - 26 - 18 * out, y - 12 - 58 * (1 - out)), nm, 46, GOLD, k, "r", sh=1.)
    x, y, v = cam.project(LA, LO + s); text(im, (x - 26, y - 22), f"{deg(round(DEC['London']))} \u00b7 51.5°N", 40, WARM, 1 - ez(t, M["slide"] - .1, M["slide"] + .3), "r", sh=1.)
    ha = 1 - ez(t, M["hook_end"] + .1, M["hook_end"] + .5); title(im, (("London is", PAPER), ("further north", GOLD), ("than Calgary.", PAPER)), ha, y=290, size=118, step=112); text(im, (W / 2, 616), "So why isn't it frozen?", 46, WARM, ha * ez(t, 1.3, 1.9), sh=.9)
    big(im, "Calgary, Canada", DEC["Calgary"], win(t, LAND - .05, T_E + .1), ez(t, word("calgary", M["london"]) - .1, word("calgary", M["london"]) + .15)); big(im, "Peace River, Alberta", DEC["PeaceRiver"], win(t, T_PR, T_SH + .2), ez(t, T_PR + .35, T_PR + .6)); big(im, "Northwest Territories", DEC["ShetlandLands"], win(t, T_NW, T_B + .4), ez(t, T_NW + .45, T_NW + .7)); return im
FLY = [("Vancouver", "Paris", T_B + .10, M["vancouver"] + 1.0), ("Montreal", "Milan", T_B + .25, M["montreal"] + 1.0), ("Toronto", "Nice", T_B + .40, word("riviera") + .1)]; FR = {"Montreal": "Montréal"}
def t0_name(c): return dict(Vancouver=T_B + .5, Montreal=M["montreal"] - .35, Toronto=M["toronto"] - .1)[c]
def shotB(t):
    k = path([(T_B - .4, 50, -62, 1.30, 1160, 20), (T_B + 1.0, 49.5, -50, 1.18, 1160, 20), (M["vancouver"] + .3, 48.4, -10, .80, 1180, 21), (M["montreal"] + .2, 46.9, 2.0, .47, 1190, 21), (M["toronto"] + .6, 45.4, 4.6, .37, 1190, 21), (T_C + .4, 45.0, 5.2, .345, 1190, 21)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); L = []; pins = []
    for c, e, t0, t1 in FLY:
        la, l0 = P[c]; l1 = P[e][1]; u = min(max((t - t0) / (t1 - t0), 0), 1); v = .25 * u + .75 * u * u * (3 - 2 * u); up = lambda q: .045 * math.sin(math.pi * q); pts, al = [], []
        for q in np.linspace(0, v, 150): x, y, vis = cam.project(la, l0 + (l1 - l0) * q, up(q)); pts.append((x, y)); al.append((.30 + .70 * math.exp(-(v - q) * 9)) * vis)
        L += [(pts, al, 4.6, (196, 150, 108)), (pts, [a * .9 for a in al], 2.0, (255, 236, 200))]; x, y, vis = cam.project(la, l0 + (l1 - l0) * v, up(v)); pins.append((x, y, vis, t1, c, e))
    strokes(im, L, 7, .85)
    for x, y, vis, t1, c, e in pins:
        if not vis: continue
        h = t - t1; o = ez(t, t0_name(c), t0_name(c) + .3); dot(im, x, y, 9, COLD, 1); ring(im, x, y, 34 + 4 * math.sin(t * 5), 3.2, 130 * o, (.70, .84, 1))
        if 0 < h < .9: ring(im, x, y, 12 + 130 * h ** .7, 5, 150 * (1 - h / .9) ** 1.5, (.8, .9, 1))
        dy = {"Vancouver": -10, "Montreal": -12, "Toronto": 12}[c]; text(im, (x - 48, y + dy), FR.get(c, c), 46, COLD, o, "r", sh=1.)
        if h > -.25: place(im, cam, *P[e], e, "l", GOLD, ez(h, -.25, .1), size=46, dx=48, dy=dy + (16 if e == "Paris" else 0))
    for i, (c, e, t0, t1) in enumerate(FLY): a = win(t, t0_name(c) if i else M["vancouver"] - .1, (t0_name(FLY[i + 1][0]) if i < 2 else M["send"] - .1) + .1, .25, .2); b = a * ez(t, t1 - .3, t1); text(im, (W / 2, 300), FR.get(c, c), 100, PAPER, a, face="Gloock-Regular", sh=.9); text(im, (W / 2, 412), f"level with {e}.", 100, GOLD, b, face="Gloock-Regular", sh=.9)
    title(im, (("Go on, send this", PAPER), ("to a Canadian.", GOLD)), win(t, M["send"] - .05, T_C + .3, .25), size=112); return im
@lru_cache(None)
def gusts():
    r = np.random.default_rng(8); return r.random((170, 5))
def wind(im, cam, t, lon0, lon1, la0, la1, col, a, stop=None, speed=.30, up=.006):
    L = []
    for g in gusts():
        la = la0 + (la1 - la0) * g[0]; u = (g[1] + t * speed * (.7 + .6 * g[2])) % 1; pts, al = [], []
        for q in np.linspace(max(0, u - .16), u, 14):
            lo = lon0 + (lon1 - lon0) * q; l2 = la + .9 * math.sin(q * 5 + g[3] * 6) * (.5 + g[4]); x, y, v = cam.project(l2, lo, up); pts.append((x, y)); k = (q - u + .16) / .16; k = k * math.sin(math.pi * min(max(u, 0), 1)) ** .6 * v
            if stop: k *= 1 - G.S(lo, stop - 4, stop + (la - 50) * -.55)
            al.append(k * .8 * (.5 + .5 * g[2]))
        L.append((pts, al, 1.8 + 1.2 * g[4], col))
    strokes(im, L, 4, a)
def shotC(t):
    k = path([(T_C - .4, 51, -57, 1.78, 1235, 0), (M["why_end"] - .5, 51, -52, 1.64, 1225, 0), (M["ocean"] + 1.2, 50.6, -13, .74, 1185, 21), (T_D + .5, 51.2, -9.0, .62, 1185, 21)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); a = win(t, M["ocean"] - .4, T_D + 1, .7)
    if a > .01: wind(im, cam, t, -50, 6, 44, 60, WARM, a)
    line(im, cam, LA, .85 * (1 - a), P["Calgary"][1], LO, 3.0, 7); b = win(t, T_C + .1, M["ocean"] + .2); c0 = M["why"] + .3; num = lambda v: deg(round(v * ez(t, c0, c0 + .9)))
    place(im, cam, *P["Calgary"], "Calgary", "l", COLD, b, num(DEC["Calgary"]), size=50, dx=-46, dy=66); q = ez(t, T_C + .1, T_C + .4); place(im, cam, LA, LO, "London", "r", GOLD, q, size=46, dy=-62); x, y, v = cam.project(LA, LO); text(im, (x - 26, y - 14), num(DEC["London"]), 48, WARM, q, "r", sh=1.)
    title(im, (("Same line.", PAPER), ("13 degrees apart.", COLD)), b, size=108, step=112); text(im, (W / 2, 496), "December averages, 1991 to 2020", 32, PAPER, b, sh=.9); title(im, (("Mild ocean.", WARM),), win(t, word("mild") - .7, T_D + .3, .3), size=112); return im
def shotD(t):
    k = path([(T_D - .4, 47.4, -128, .60, 1185, 22), (T_S + .4, 49.6, -120.5, .47, 1185, 22)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); wind(im, cam, t, -150, -108, 43, 57, WARM, 1, stop=-119.5, speed=.34); place(im, cam, *P["Calgary"], "Calgary", "l", COLD, 1, deg(round(DEC["Calgary"])), size=46)
    q = ez(t, word("rockies") - .15, word("rockies") + .2); x, y, _ = cam.project(53.4, -121.0); text(im, (x, y), "The Rockies", 50, PAPER, q, sh=1.); x, y, _ = cam.project(49.0, -131); text(im, (max(x, 190), y), "Pacific", 46, WARM, ez(t, M["rockies"] + .35, M["rockies"] + .7), sh=1.); title(im, (("No mild ocean.", COLD),), win(t, word("rockies") - .15, T_S + .3, .25), size=104); return im
def shotE(t):
    k = path([(T_S - .1, 58, -60, 1.75, 1140, 0), (END + .3, 61, -53, 1.92, 1130, 0)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); line(im, cam, LA, .95 * ez(t, T_S, T_S + .7), P["Calgary"][1], LO, 3.0, 7); place(im, cam, *P["Calgary"], "Calgary", "l", COLD, 1, deg(round(DEC["Calgary"])), size=46, dx=-46, dy=62); place(im, cam, LA, LO, "London", "r", GOLD, 1, size=46, dy=62, dx=-40); x, y, _ = cam.project(LA, LO); text(im, (x + 40, y + 110), deg(round(DEC["London"])), 46, WARM, 1, "r", sh=1.)
    text(im, (W / 2, 262), "Same daylight.", 112, PAPER, ez(t, M["same"] - .05, M["same"] + .3), face="Gloock-Regular"); q = word("completely") - .1; text(im, (W / 2, 374), "Different sky.", 112, GOLD, ez(t, q, q + .35), face="Gloock-Regular"); return im
def cover():
    cam = G.Cam(51, LO - 57, 1.62, 42, 1200, 0); im = G.earth(3., cam); line(im, cam, LA, .95, P["Calgary"][1], LO, 3.6, 8); place(im, cam, *P["Calgary"], "Calgary", "l", COLD, 1, dx=-40, dy=70, size=62, r=11); place(im, cam, LA, LO, "London", "r", GOLD, 1, dx=-20, dy=-70, size=62, r=11); title(im, (("London is", PAPER), ("further north", GOLD), ("than Calgary.", PAPER)), 1, 316, 136, 124, 1.); brand(im); return np.clip(im, 0, 255).astype(np.uint8)
CUTS = [(T_B, shotA, shotB, .34), (T_C, shotB, shotC, .34), (T_D, shotC, shotD, .34), (T_S, shotD, shotE, .34)]
def frame(t):
    shot = shotA
    for c, a, b, d in CUTS:
        if c <= t < c + d: k = ez(t, c, c + d); im = a(t) * (1 - k) + b(t) * k; break
        if t >= c + d: shot = b
    else: im = shot(t)
    caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(3)
    if sys.argv[1] == "--one":
        Image.fromarray(frame(float(sys.argv[3]))).save(sys.argv[2], quality=93)
    if sys.argv[1] == "--cover": Image.fromarray(cover()).save(sys.argv[2], quality=94)
    if sys.argv[1] == "--stills":
        o = [cv2.resize(frame(float(t)), (540, 960), interpolation=cv2.INTER_AREA) for t in sys.argv[3:]]; Image.fromarray(np.hstack(o)).save(sys.argv[2], quality=92)
    if sys.argv[1] == "--part":
        import imageio_ffmpeg
        i, n = int(sys.argv[2]), int(sys.argv[3]); N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", sys.argv[4]], stdin=subprocess.PIPE)
        for k in range(a, b): p.stdin.write(frame(k / FPS).tobytes()); print(k, flush=True)
        p.stdin.close(); assert p.wait() == 0
