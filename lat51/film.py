"""film.py: "London is further north than Calgary." The globe part, 0 to 39.2 s, timed to data/marks.json and data/words.json.
py film.py --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); P = json.load(open(f"{HERE}/data/facts.json"))["places"]; D = P["Calgary"][1] - P["London"][1]
END = M["same"] + .55; GOLD, PAPER, ICE, WARM = (255, 211, 128), (255, 252, 244), (14, 38, 84), (255, 178, 104); SNOWY = (190, 224, 255)      # ICE: navy lettering with a white halo, for places on snow
LAND = M["land_end"] - .32; T_B, T_C, T_D = M["other"] - .12, M["why"] - .16, M["rockies"] - .2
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
    q = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; r = im[y0:y1, x0:x1]; dark = col == ICE; k = s1[q][..., None] * a * (.92 if dark else 1); r *= 1 - k; r += k * (A(246, 250, 255) if dark else A(8, 18, 44) * .8); m = m[q][..., None] * a; r *= 1 - m; r += m * A(*col)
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
def slide(t): u = min(max(t / LAND, 0), 1); return D * (.022 + .978 * (.14 * u + .86 * (u * u * (3 - 2 * u))) if u < 1 else 1)
def shotA(t):
    e = slide(t) / D; s = slide(t); k = path([(0, 54.0, 0, .47, 1200, 28), (2.4, 52.6, 0, .66, 1170, 26), (5.4, 51.6, 0, .70, 1130, 25), (LAND, 51.6, 0, .50, 1080, 25), (M["london"] + 1.0, 51.7, 0, .36, 1010, 22), (M["edinburgh"] - .1, 52.4, 0, .36, 1000, 22), (M["edinburgh"] + 1.2, 55.8, 0, .37, 960, 22), (M["shetland"] + .5, 58.4, 0, .37, 960, 22), (M["shetland"] + 1.4, 59.6, 0, .38, 980, 22), (T_B + .3, 56.0, 0, .56, 1060, 24)], t)
    lo = path([(0, -5.0), (1.4, -9.5), (4.2, -50), (6.6, -97), (LAND, -114.6), (T_B + .3, -114.8)], t)[0]; cam = G.Cam(k[0], lo, k[1 + 1], 42, k[3], k[4])
    lift = .030 + .026 * math.sin(math.pi * min(t / LAND, 1)); d = ez(t, LAND - .62, LAND) ; lift *= 1 - d; hit = max(t - LAND, 0); lift += .0032 * math.exp(-hit * 5) * abs(math.sin(hit * 11)) if t > LAND else 0; lift = max(lift, .0075)
    glow = .55 + (.9 * math.exp(-hit * 2.6) - .20 * ez(hit, 0, 1.2) if t >= LAND else 0); im = G.earth(t, cam, s, lift, glow, ghost=1.); la = P["London"][0]
    x, y, v = cam.project(la, P["London"][1] + s, lift * .42)
    L = [(q, [.8] * len(q), 2.0, GOLD) for q in seg(cam, la, -140, 12, 200)]; strokes(im, L, 5, .72 * (1 - .75 * ez(t, M["edinburgh"] - .2, M["edinburgh"] + .6)))
    if t > LAND - .02:                                       # snow thrown up in a ring as it lands
        q = ez(hit, 0, 1.1); r = 60 + 420 * hit ** .6; Y, X = np.mgrid[:H, :W].astype(f); cx, cy, _ = cam.project(54.2, -2.6 + s); dd = np.hypot(X - cx, (Y - cy) / .92); im += (np.exp(-((dd - r) / (26 + 60 * hit)) ** 2) * 105 * (1 - q))[..., None] * A(.95, .98, 1)
    b = M["edinburgh"] - .1; al = win(t, LAND + .15, b + .5); place(im, cam, P["Calgary"][0], P["Calgary"][1], "Calgary", "l", ICE, max(al, win(t, 5.3, LAND + .2)), dx=28, dy=36, size=50); place(im, cam, la, P["London"][1] + s, "London", "l", GOLD, 1 - ez(t, b, b + .5), dy=-24, dx=28, size=50)
    a2 = win(t, M["edinburgh"] - .05, M["shetland"] + 1.3); place(im, cam, 55.952, P["Edinburgh"][1] + s, "Edinburgh", "l", GOLD, a2, dy=28, size=48); place(im, cam, *P["PeaceRiver"], "Peace River, Alberta", "l", ICE, win(t, M["edinburgh"] + .55, M["shetland"] + 1.1), dy=-30, size=42)
    a3 = win(t, M["shetland"] + .25, T_B + .5); place(im, cam, *[P["Lerwick"][0], P["Lerwick"][1] + s], "Shetland", "l", GOLD, a3, dx=30, dy=-40, size=50)
    a4 = win(t, M["shetland"] + .85, T_B + .5)
    if a4 > .01:
        strokes(im, [(q, [.9] * len(q), 2.0, SNOWY) for q in seg(cam, 60, -120, -110, 40)], 4, .8 * a4); x6, y6, _ = cam.project(60, -118.6); text(im, (x6, y6 - 58), "Northwest", 40, ICE, a4); text(im, (x6, y6 - 20), "Territories", 40, ICE, a4); text(im, (x6, y6 + 30), "Alberta", 40, ICE, a4)
    ha = 1 - ez(t, M["hook_end"] + .05, M["hook_end"] + .5)
    for i, l in enumerate(("London is", "further north", "than Calgary.")): text(im, (W / 2, 300 + i * 116), l, 122, GOLD if i == 1 else PAPER, ha, face="Gloock-Regular", sh=.75)
    return im
FLY = [("Vancouver", "Paris", T_B + .10, M["vancouver"] + 1.05, WARM), ("Montreal", "Milan", T_B + .25, M["montreal"] + 1.1, WARM), ("Toronto", "Nice", T_B + .40, M["toronto"] + 2.45, WARM)]
def shotB(t):
    k = path([(T_B - .4, 50, -62, 1.30, 1120, 25), (T_B + 1.0, 49.5, -50, 1.18, 1120, 25), (M["vancouver"] + .3, 48.8, -12, .80, 1110, 25), (M["montreal"] + .2, 47.6, 2.0, .47, 1060, 24), (M["toronto"] + .6, 46.4, 4.8, .37, 1010, 23), (T_C + .4, 46.0, 5.4, .345, 1010, 23)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); L = []; pins = []
    for c, e, t0, t1, col in FLY:
        la, l0 = P[c]; l1 = P[e][1]; u = min(max((t - t0) / (t1 - t0), 0), 1); v = u * u * (3 - 2 * u); v = .25 * u + .75 * v; lo = l0 + (l1 - l0) * v; pts, al = [], []
        for q in np.linspace(0, v, 150):
            x, y, vis = cam.project(la, l0 + (l1 - l0) * q, .045 * math.sin(math.pi * q) * (1 - .0 * v)); pts.append((x, y)); al.append((.34 + .66 * math.exp(-(v - q) * 9)) * vis)
        L.append((pts, al, 3.0, col)); x, y, vis = cam.project(la, lo, .045 * math.sin(math.pi * v)); pins.append((x, y, vis, u, t1, c, e, col))
    strokes(im, L, 6, .95)
    for x, y, vis, u, t1, c, e, col in pins:
        if not vis: continue
        dot(im, x, y, 10, GOLD, 1); h = t - t1; nm = {"Montreal": "Montréal"}.get(c, c)
        if 0 < h < .9: Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, Y - y) - 12 - 130 * h ** .7) / 5) ** 2) * 190 * (1 - h / .9) ** 1.5)[..., None] * A(1, .82, .5)
        dy = {"Vancouver": -4, "Montreal": -8, "Toronto": 10}[c]; text(im, (x - 28, y + dy), nm, 46, GOLD, ez(t, t0_name(c), t0_name(c) + .3), "r")
        if h > -.25: place(im, cam, *P[e], e, "l", PAPER, ez(h, -.25, .1), size=46, dy=dy + (10 if e == "Paris" else 0))
    a = win(t, M["send"] - .05, T_C + .5, .25); text(im, (W / 2, 318), "Send this", 116, PAPER, a, face="Gloock-Regular"); text(im, (W / 2, 432), "to a Canadian.", 116, GOLD, a, face="Gloock-Regular"); return im
def t0_name(c): return dict(Vancouver=T_B + .5, Montreal=M["montreal"] - .35, Toronto=M["toronto"] - .1)[c]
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
    k = path([(T_C - .4, 50.5, -60, 1.36, 1130, 25), (M["why_end"] - .3, 50.5, -52, 1.24, 1130, 25), (M["ocean"] + 1.3, 51.5, -13, .66, 1080, 27), (T_D + .5, 52, -9.5, .56, 1080, 27)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); a = win(t, M["ocean"] - .5, T_D + 1, .7)
    if a > .01: wind(im, cam, t, -50, 6, 44, 60, WARM, a)
    q = 1 - .0; num = lambda v, t0: f"{v * ez(t, t0, t0 + .9):+.0f}°C".replace("-", "−").replace("+0", "0").replace("−0", "0"); c0 = M["why"] + .35
    strokes(im, [(p, [.8] * len(p), 2, GOLD) for p in seg(cam, 51.5, -140, 12, 200)], 5, .6 * (1 - a))
    b = win(t, T_C + .1, M["ocean"] + .3); place(im, cam, *P["Calgary"], "Calgary", "l", ICE, b, num(-7, c0), size=46); place(im, cam, *P["London"], "London", "r", GOLD, ez(t, T_C + .1, T_C + .4), num(6, c0), size=46, dy=-20)
    text(im, (W / 2, 330), "Same line.", 104, PAPER, b, face="Gloock-Regular"); text(im, (W / 2, 436), "13 degrees apart.", 104, SNOWY, b, face="Gloock-Regular"); text(im, (W / 2, 514), "December average, ERA5 1991–2020", 28, PAPER, b * .9); return im
def shotD(t):
    k = path([(T_D - .4, 48.6, -127, .56, 1120, 33), (END, 50.2, -119.5, .45, 1090, 33)], t); cam = G.Cam(k[0], k[1], k[2], 42, k[3], k[4]); im = G.earth(t, cam); wind(im, cam, t, -150, -108, 43, 57, WARM, 1, stop=-119.5, speed=.34); place(im, cam, *P["Calgary"], "Calgary", "l", ICE, 1, "−7°C", size=48)
    x, y, _ = cam.project(51.9, -119.6); text(im, (x, y - 40), "The Rockies", 42, PAPER, ez(t, M["rockies"] + 1.5, M["rockies"] + 1.9)); x, y, _ = cam.project(49.2, -130.5); text(im, (max(x, 200), y), "Pacific", 42, WARM, ez(t, M["rockies"] + .35, M["rockies"] + .7)); return im
def cover():
    cam = G.Cam(53.4, -114.4, .43, 42, 1235, 27); im = G.earth(9.5, cam, D, .012, .5); strokes(im, [(q, [.8] * len(q), 2.4, GOLD) for q in seg(cam, 51.5085, -140, -90, 200)], 5, .75); place(im, cam, *P["Calgary"], "Calgary", "l", ICE, 1, dx=30, dy=44, size=58, r=11); place(im, cam, P["London"][0], P["London"][1] + D, "London", "l", GOLD, 1, dx=30, dy=-30, size=58, r=11)
    for i, l in enumerate(("London is", "further north", "than Calgary.")): text(im, (W / 2, 316 + i * 122), l, 132, GOLD if i == 1 else PAPER, 1, face="Gloock-Regular", sh=1.)
    brand(im); return np.clip(im, 0, 255).astype(np.uint8)
CUTS = [(T_B, shotA, shotB, .34), (T_C, shotB, shotC, .34), (T_D, shotC, shotD, .34)]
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
