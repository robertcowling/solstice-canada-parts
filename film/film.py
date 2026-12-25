"""film.py: "Planes almost never cross Tibet." py film.py --stills OUT.jpg t t .. | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G, island as I
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "air")); import shots as Q, ground as GR
cv2.setNumThreads(int(os.environ.get("CVT", 2))); HERE, W, H, FPS, f, A, S = G.HERE, G.W, G.H, 30, np.float32, G.A, G.S
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); END = M["nobody"] + .05
GOLD, PAPER, ICE, WARM = (255, 216, 146), (250, 247, 240), (190, 212, 248), (255, 178, 116)
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s)
def text(im, xy, s, size, col=PAPER, a=1., anchor="mm", face="Inter-Bold", sh=.85):
    if a <= .01: return
    ft = font(face, size); w, h = int(ft.getlength(s)) + 120, int(size * 1.6) + 90; x, y = xy; ax = {"m": w / 2, "l": 60, "r": w - 60}[anchor[0]]; m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((ax, h / 2), s, font=ft, fill=255, anchor=anchor[0] + "m")
    fx, fy = x - ax, y - h / 2; ix, iy = math.floor(fx), math.floor(fy); m = cv2.warpAffine(np.asarray(m), np.float32([[1, 0, fx - ix], [0, 1, fy - iy]]), (w, h)).astype(f) / 255
    s1 = np.clip(cv2.GaussianBlur(m, (0, 0), 2.6) * 1.7 + cv2.GaussianBlur(m, (0, 0), 13) * 1.5, 0, 1) * sh; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 <= x0 or y1 <= y0: return
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; k = s1[q][..., None] * a; r *= 1 - k; r += k * A(7, 9, 24) * .8; m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
def glow(im, x, y, r, col, a, big=2.6):
    k = int(r * big * 2.4) + 2; x0, x1, y0, y1 = max(0, int(x - k)), min(W, int(x + k)), max(0, int(y - k)), min(H, int(y + k))
    if x1 <= x0 or y1 <= y0 or a <= .01: return
    Yy, Xx = np.ogrid[y0:y1, x0:x1]; d = np.hypot(Xx + .5 - x, Yy + .5 - y); s = im[y0:y1, x0:x1]; s += (np.exp(-(d / (r * big)) ** 2) * .55 * a)[..., None] * A(*col); c = (np.clip(r - d + .5, 0, 1) * a)[..., None]; s *= 1 - c; s += c * A(255, 246, 224)
def lay(): return np.zeros((H * 2, W * 2, 3), np.uint8)
def add(im, l, blur=0., gain=1., cover=0.):
    l = cv2.resize(l, (W, H), interpolation=cv2.INTER_AREA).astype(f) * gain
    if cover: im *= 1 - np.clip(l.max(-1, keepdims=True) / 255, 0, 1) * cover
    im += l + (cv2.GaussianBlur(l, (0, 0), blur) * 1.5 if blur else 0)
def poly(l, pts, col, w, closed=False): cv2.polylines(l, [np.round(np.asarray(pts) * 32).astype(np.int32)], closed, tuple(int(c) for c in col), max(1, int(round(w * 2))), cv2.LINE_AA, 4)
# ---------- the lights: real flights, each running along its own reports at its own speed
@lru_cache(None)
def flights():
    z = np.load(f"{HERE}/data/lights.npz"); d, s = z["d"], z["s"]; r = np.random.default_rng(11); o = []
    for a, b in zip(s, s[1:]): v = G.vec(d[a:b, 0].astype(float), d[a:b, 1].astype(float)); o.append((v, d[a:b, 2].astype(float), r.random(), r.random()))
    return o
RATE, TAIL = 1.05, .55                                       # hours of flight a second; hours of tail
def lights(im, cam, t, a, r=2.6, share=1.):
    if a <= .01: return
    l = lay(); hd = []
    for v, h, p, q in flights():
        if q > share: continue
        T = h[-1] + TAIL; n = ((t * RATE + p * 40) % (T + 1.2)); 
        if n > T: continue
        hh = np.linspace(max(0, n - TAIL), min(n, h[-1]), 8); w = np.stack([np.interp(hh, h, v[:, k]) for k in range(3)], 1); w /= np.linalg.norm(w, axis=1)[:, None]; x, y, s = cam.project(w * 1.0015)
        if not s.all() or x.max() < -20 or x.min() > W + 20 or y.max() < -20 or y.min() > H + 20: continue
        e = float(S(math.degrees(math.asin(w[-1, 2])), -10.5, -2)) * min(1, n / .5) * (1 if n < h[-1] else 1 - (n - h[-1]) / TAIL)
        for k in range(7): c = (k + 1) / 7; cv2.line(l, (int(x[k] * 32), int(y[k] * 32)), (int(x[k + 1] * 32), int(y[k + 1] * 32)), tuple(int(u * c * c * e) for u in (255, 214, 150)), max(1, int(r * 1.15)), cv2.LINE_AA, 4)
        if n < h[-1]: hd.append((x[-1], y[-1], e))
    m = lay()
    for x, y, e in hd: cv2.circle(m, (int(x * 32), int(y * 32)), int(r * 32), tuple(int(u * e) for u in (255, 240, 212)), -1, cv2.LINE_AA, 4)
    add(im, l, 3, a * .8); add(im, m, 5, a)
# ---------- cameras (lat, lon, distance, height on screen, tilt)
C_R0, C_R1, C_G0, C_G1 = Q.A0, Q.C1, Q.D0, Q.D1
KEYS = {"a": [(0, 33.5, 86, .84, 1010, 13), (M["hook_end"], 33.5, 85, .93, 1010, 12), (M["bend"] + 2.6, 36, 66, 1.62, 1010, 6), (M["bend_end"], 35, 73, 1.40, 1000, 8), (M["real"] + .2, 30, 84, 1.05, 1000, 14), (C_R0 + .3, 24, 96, .50, 1000, 24)],
        "d": [(C_R1 - .4, 32.5, 86.5, .70, 1010, 24), (M["ground"] + 4.4, 32.5, 87.0, .60, 1010, 33), (M["ground_end"] + .3, 32.5, 87.5, .57, 1010, 34), (M["rough"] + 1.2, 31, 87, .46, 1000, 22), (M["rough_end"], 31, 90, .44, 1000, 22), (M["lhasa"] + .8, 30.2, 92.5, .36, 1000, 18), (M["lhasa"] + 2.2, 30.4, 92.5, .37, 1000, 18), (M["lhasa_end"] - 2.2, 33.2, 92, .56, 1000, 14), (M["lhasa_end"], 33.2, 91, .58, 1000, 14), (M["round_end"], 33.5, 82, 1.10, 1000, 10), (END + .5, 33.5, 74, 1.42, 1000, 6)]}
def camera(k, t):
    from scipy.interpolate import PchipInterpolator
    q = np.array(KEYS[k], float); c = lambda x: np.array(PchipInterpolator(q[:, 0], q[:, 1:])(np.clip(x, q[0, 0], q[-1, 0]))); g = np.linspace(-.45, .45, 9); w = np.exp(-(g / .28) ** 2); v = (np.stack([c(t + x) for x in g]) * w[:, None]).sum(0) / w.sum(); return G.Cam(v[0], v[1], v[2], v[3], v[4])
# ---------- words
LINES = """Look.|Flights between Europe and Asia|bend right around it,|and leave a hole in the sky.|Every light here|is a real plane,|radioing in the weather|from wherever it was.|It isn't closed.|And it isn't Everest.|Jets cruise higher than that.|The problem is getting down.|If a cabin loses pressure,|pilots drop to around 10,000 feet,|where you can breathe|without a mask.|But here,|the ground is higher than that.|And it stays that high,|over an area 11 times|the size of the UK.|Add rough air off the mountains,|and very few places to land.|Some planes do fly in to Lhasa.|But only a handful of airlines|are cleared for the main route across,|with escape routes|planned in advance.|Everyone else goes round.""".split("|")
def phrases():
    i = next(k for k, w in enumerate(WORDS) if w[2] == "Look."); o = []
    for L in LINES: n = len(L.split()); g = WORDS[i:i + n]; assert " ".join(w[2] for w in g) == L, (L, g); o.append([g[0][0], 0, g[-1][1], L]); i += n
    for a, b in zip(o, o[1:]): a[1] = b[0]
    o[-1][1] = 99; return o
PH = phrases(); QUIET = [(0, M["hook_end"] + .2), (M["nobody"] - .1, 99)]
def caption(im, t, y=1478):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET): k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, 54 if font("Inter-Bold", 54).getlength(s) < 960 else 47, PAPER, k, sh=1.)
def title(im, L, a, y=300, size=110, step=112):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=.9)
def shade(im, a=1.): Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - a * (.34 * np.clip((.27 - Y) / .27, 0, 1) + .58 * np.clip((Y - .66) / .24, 0, 1))
def tag(im, cam, la, lo, s, a, side="l", dx=22, dy=0, size=40, col=PAPER, r=6):
    x, y, v = cam.at(la, lo)
    if v and a > .01: glow(im, x, y, r, col, a); text(im, (x + (dx if side == "l" else -dx), y + dy), s, size, col, a, side, sh=1.)
# ---------- the flying shots: plates from air/, words pinned to real places through the same camera
PLATES = os.environ.get("PLATES", f"{HERE}/air/plates")
def aim(t):
    """-> project(lat, lon, metres) for the flying camera at t"""
    q = Q.at(t); h = math.radians(90 - q["heading"]); B = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1.]]); p = np.array(q["pos"]); c = p + B @ np.array(q["cam"], float); a = p + B @ np.array(q["look"], float); F = (a - c) / np.linalg.norm(a - c); r = np.cross(F, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, F); k = math.radians(q.get("cant", 0)); r, u = r * math.cos(k) + u * math.sin(k), u * math.cos(k) - r * math.sin(k); fo = W / 2 / math.tan(math.radians(q["fov"]) / 2); P = GR.Place(*Q.PLACES[q["place"]]["at"])
    def go(v): d = np.asarray(v) - c; z = d @ F; return W / 2 + fo * (d @ r) / z, H / 2 - fo * (d @ u) / z + q.get("shift", 0.) * W
    return lambda la, lo, m: go([float(x) for x in P.xyz(la, lo, m)]), go(p), q
def plate(t):
    p = f"{PLATES}/{round(t * FPS):05d}"; a = cv2.imread(p + ".jpg") if os.path.exists(p + ".jpg") else cv2.imread(p + ".png"); assert a is not None, p; return cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)[..., ::-1].astype(f) if a.shape[1] != W else a[..., ::-1].astype(f)
DROP = Q.DROP; GR0 = M["ground"]
def flying(t):
    im = plate(t); Y = np.linspace(0, 1, H, dtype=f)[:, None, None]; im *= 1 - .46 * np.clip((.30 - Y) / .30, 0, 1) - .50 * np.clip((Y - .68) / .26, 0, 1); to, (jx, jy), q = aim(t)
    if t < Q.A1:
        x, y = to(27.9881, 86.9250, 8849); a = ez(t, Q.A0 + 1.0, Q.A0 + 1.5); line = lay(); poly(line, [(x, y - 14), (x, y - 86)], [v * a for v in PAPER], 2.2); add(im, line, 0, 1., cover=.8); text(im, (x, y - 172), "Everest", 60, PAPER, a, face="Gloock-Regular", sh=1.); text(im, (x, y - 116), "29,032 ft", 40, PAPER, a, sh=1.); text(im, (W / 2, jy - 150), "Cruising, about 38,000 ft", 40, GOLD, win(t, word("jets") - .1, Q.A1 + .1, .3, .2), sh=1.)
    elif t < Q.B1:
        ft = Q.altitude(t) / Q.FT; a = ez(t, Q.A1 + .5, Q.A1 + 1.); text(im, (W / 2, 1180), f"{round(ft / 100) * 100:,} ft", 116, GOLD, a, face="Gloock-Regular", sh=1.); text(im, (W / 2, 1266), "you can breathe here", 42, PAPER, ez(t, word("where", M["down"]) - .1, word("where", M["down"]) + .3), sh=1.)
    elif t < Q.C1: a = ez(t, word("ground", GR0) - .1, word("ground", GR0) + .4); x, y = to(30.68, 90.62, 4720); x = min(max(x, 200), 880); line = lay(); poly(line, [(x, y + 6), (x, 1168)], [v * a for v in PAPER], 2.2); add(im, line, 0, 1., cover=.8); glow(im, x, y, 6, GOLD, a); text(im, (W / 2, 1210), "This lake: 15,500 ft up", 64, GOLD, a, face="Gloock-Regular", sh=1.); text(im, (W / 2, 1280), "Namtso, Tibet", 40, PAPER, a, sh=1.)
    title(im, [("Not closed.", PAPER), ("Not Everest.", GOLD)], win(t, Q.A0 + .35, M["down"] - .05), 292, 100, 104); title(im, [("The problem is", PAPER), ("getting down", GOLD)], win(t, M["down"] - .02, GR0 - .08), 292, 100, 104)
    if Q.B1 <= t < 34: title(im, [("Here, the ground", PAPER), ("is higher", GOLD)], ez(t, GR0 + .05, GR0 + .4), 292, 100, 104)
    if t >= 34: title(im, [("Rough air,", PAPER)], ez(t, M["rough"] + .05, M["rough"] + .35), 292, 100, 104)
    text(im, (W / 2, 1395), "Real ground, true scale. The drop is sped up." if Q.A1 <= t < Q.B1 else "Real ground, true scale. Jet drawn by us.", 26, PAPER, .8, sh=1.); return im
AIR = json.load(open(f"{HERE}/data/airports.json", encoding="utf-8"))
def world(t):
    k = "a" if t < C_R0 + .01 else "d"; cam = camera(k, t); T_UK = word("over", M["ground"]) - .1; T11 = word("11", M["ground"]) - .1; T_FEW = word("few", M["rough"]) - .5
    li = win(t, C_R1 - .5, T_FEW + .5, .3, .7); fl = 1 - .62 * win(t, C_R1 - .5, M["rough_end"] + .6, .3, .7); hk = 1 - ez(t, M["bend_end"] - .6, M["bend_end"] + .2); im = G.earth(cam, hole=.55 * hk + .25 * (1 - hk) * (1 - li), flow=fl * (1 - .35 * win(t, M["real"] - .2, C_R0 + .5, .6, .1)), lit=li, edge=li * .9 + .0); z = cam.dist; lights(im, cam, t, (1 - .7 * li), 2.3 + .9 * S(1.2 - z, 0, .8), 1. if z > .5 else .75)
    shade(im)
    # hook: it is all there on frame 0
    title(im, [("Planes almost never", PAPER)], 1 - ez(t, M["bend_end"] - .1, M["bend_end"] + .25), 268, 88); text(im, (W / 2, 390), "cross Tibet", 150, GOLD, 1 - ez(t, M["bend_end"] - .1, M["bend_end"] + .25), face="Gloock-Regular")
    a = win(t, -1, M["bend_end"] + .3, .3, .4); x, y, _ = cam.at(33.4, 88); text(im, (x, y), "TIBET", int(100 - 34 * ez(t, M["hook_end"], M["bend"] + 2)), (18, 26, 64), a * .97, face="Gloock-Regular", sh=0) if k == "a" else None
    b = win(t, M["bend"] + .2, M["real"] + .1, .4, .4)
    for n, la, lo, s in (("Europe", 47, 19, "l"), ("India", 21.5, 78.5, "l"), ("China", 31.5, 112, "l")):
        x, y, v = cam.at(la, lo)
        if v and 30 < x < 1000: text(im, (max(x, 104), y), n, 40, PAPER, b * .95 * ez(x, 30, 62), sh=1.)
    title(im, [("Every light:", PAPER), ("a real plane", GOLD)], win(t, M["real"] + .1, C_R0 + .3, .35, .2), 292, 100, 104)
    if k == "d":
        title(im, [("All above 10,000 ft", GOLD)], win(t, C_R1 + .15, T11 + .05), 300, 92); q = win(t, T_UK - .75, 99, .3, .4); up = ez(t, T_UK - .75, T_UK + .45); set_ = ez(t, T_UK + .75, T_UK + 1.95); dn = ez(t, M["rough"] - .25, M["rough"] + .35); I.draw(im, cam, 32.6 - 5.0 * up * (1 - set_), 86.4, q * (1 - dn), 1450 * up - 1220 * set_ + 12 * math.sin((t - T_UK) * 1.9) * up + 300 * dn, -16 * (1 - up) + 2.5 * math.sin((t - T_UK) * .9)); x, y, _ = cam.at(33.4, 92.4); g = ez(t, T_UK + 1.55, T_UK + 1.9) * (1 - dn); text(im, (x, y), "The UK", 66, (52, 18, 22), g, "l", face="Gloock-Regular", sh=0); text(im, (x + 2, y + 54), "to scale", 36, (52, 18, 22), g, "l", sh=0); title(im, [("11 times the size", PAPER), ("of the UK", GOLD)], win(t, T11, M["rough"] + .1), 284, 98, 102)
        title(im, [("Rough air,", PAPER)], win(t, M["rough"] + .05, M["lhasa"]), 292, 100, 104); title(im, [("few places to land", GOLD)], win(t, T_FEW, M["lhasa"]), 396, 96)
        ap = win(t, T_FEW - .1, M["lhasa"] + 1.6, .5, .5)
        if ap > .01:
            for la, lo, ft, *_ in AIR: x, y, v = cam.at(la, lo); (glow(im, x, y, 4.6 if ft > 9500 else 3.6, WARM if ft > 9500 else ICE, ap * (1 if ft > 9500 else .75)) if v and -10 < x < W + 10 and -10 < y < H + 10 else None)
            text(im, (W / 2, 1392), "Airports with scheduled flights", 32, ICE, ap)
        tag(im, cam, 29.298, 90.912, "Lhasa", win(t, M["lhasa"] + .3, M["lhasa_end"] - .2), "l", 24, 0, 50, GOLD, 8); title(im, [("Some do fly in", PAPER), ("to Lhasa", GOLD)], win(t, M["lhasa"] + .05, word("but", M["lhasa"]) - .1), 292, 100, 104)
        title(im, [("Only a handful", GOLD), ("are cleared to cross", PAPER)], win(t, word("handful") - .3, M["lhasa_end"] + .25), 292, 92, 104); title(im, [("Everyone else", PAPER), ("goes round", GOLD)], win(t, M["round"] - .05, M["nobody"] - .1), 292, 104, 108)
    return im
def frame(t):
    CUTS = ((C_R0, world, flying), (C_R1, flying, world), (C_G0, world, flying), (C_G1, flying, world)); sc = world
    for c, a, b in CUTS: sc = b if t >= c else sc
    im = sc(t)
    for c, a, b in CUTS:                                      # a quick dissolve at each cut
        if c <= t < c + .2: k = ez(t, c, c + .2); im = im * k + a(c - .02) * (1 - k)
    for c in (Q.A1, Q.B1):
        if c <= t < c + .2: k = ez(t, c, c + .2); im = im * k + flying(c - .02) * (1 - k)
    raw = sc is flying
    caption(im, t); text(im, (W / 2, 1566), "warmsector.com", 31, PAPER, .92, sh=.8); text(im, (W / 2, 1612), "Aircraft weather reports, Dec 2025 to Dec 2026: NOAA NNJA", 21, ICE, .7, sh=.8)
    im = np.clip(im, 0, None); hi = np.clip(im - 200, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 7) * .25; im = im if raw else 255 * (1 - np.exp(-im / 255 * 1.62)) / (1 - math.exp(-1.62)); n = np.random.default_rng(int(t * 30) % 7).normal(0, .8, (H, W, 1)); return np.clip(im + n, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "--stills":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex: L = list(ex.map(lambda s: cv2.resize(frame(float(s)), (540, 960), interpolation=cv2.INTER_AREA), sys.argv[3:]))
        n = 6; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 90])
    if k == "--one": cv2.imwrite(sys.argv[2], frame(float(sys.argv[3]))[..., ::-1], [1, 94])
    if k == "--part":
        import imageio_ffmpeg
        i, n, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; N = round(END * FPS); a, b = N * i // n, N * (i + 1) // n; p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", o], stdin=subprocess.PIPE)
        for j in range(a, b): p.stdin.write(frame(j / FPS).tobytes())
        p.stdin.close(); assert p.wait() == 0; print("part", i, a, b)
    if k == "--cover":
        c = G.Cam(32.5, 86.5, .80, 1090, 15); im = G.earth(c, flow=1., hole=.75); lights(im, c, 6., 1., 3.); shade(im); text(im, (W / 2, 392), "Almost no", 168, PAPER, 1., face="Gloock-Regular"); text(im, (W / 2, 560), "planes fly here", 146, GOLD, 1., face="Gloock-Regular"); x, y, _ = c.at(33.2, 88); text(im, (x, y), "TIBET", 128, (18, 26, 64), .97, face="Gloock-Regular", sh=0); text(im, (W / 2, 1480), "warmsector.com", 44, PAPER, .95)
        im = np.clip(im, 0, None); hi = np.clip(im - 200, 0, None); im = im + cv2.GaussianBlur(hi, (0, 0), 7) * .25; im = 255 * (1 - np.exp(-im / 255 * 1.62)) / (1 - math.exp(-1.62)); cv2.imwrite(sys.argv[2], np.clip(im, 0, 255).astype(np.uint8)[..., ::-1], [1, 94])
