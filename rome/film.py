"""film.py: "Rome is further north than New York." Europe is already sliding west on frame 0. Three landings, each colder than the last, then the reason: the wind. Vancouver tests it, and Rome's snow of February 2018 is what happens when the wind turns round.
py film.py --one OUT.jpg t | --stills OUT.jpg t t t | --part i n OUT.mp4 | --cover OUT.jpg"""
import json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import globe as G
HERE, W, H, FPS, f, A = G.HERE, G.W, G.H, 30, np.float32, G.A
M = json.load(open(f"{HERE}/data/marks.json")); WORDS = json.load(open(f"{HERE}/data/words.json", encoding="utf-8")); FA = json.load(open(f"{HERE}/data/facts.json"))
P = FA["places"]; P["St Andrews"]["jan"], P["Unstad"]["jan"] = 3.8, 0.; SL = -FA["slide_deg_west"]; GOLD, PAPER, COLD, WARM, ICE = (255, 214, 140), (255, 250, 242), (176, 208, 255), (255, 178, 120), (14, 38, 84); END = M["print"] + .35
def word(w, after=0.): return next(a for a, b, x in WORDS if x.lower().startswith(w) and a >= after)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def win(t, a, b, i=.3, o=.3): return ez(t, a, a + i) * (1 - ez(t, b - o, b))
def path(keys, t):
    """One smooth move through the keys, without stopping at each."""
    from scipy.interpolate import PchipInterpolator
    k = np.array(keys, float); return tuple(PchipInterpolator(k[:, 0], k[:, 1:])(min(max(t, k[0, 0]), k[-1, 0])))
# St Andrews and Lofoten: the official station averages (Leuchars 3.8, Leknes 0), because ERA5's grid square there is partly sea and reads 1 to 2 degrees too mild.
# ---------- words
@lru_cache(None)
def font(n, s): return ImageFont.truetype(f"{HERE}/fonts/{n}.ttf", s, layout_engine=ImageFont.Layout.BASIC)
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
    n = [w for w in WORDS if w[0] >= b - .01][:2]; return any(re.search(r"[.?!]$", w[2]) for w in n)
def left(b):
    """Words still to come in this sentence."""
    n = [w for w in WORDS if w[0] >= b - .01]; return next((i + 1 for i, w in enumerate(n) if re.search(r"[.?!]$", w[2])), 9)
def phrases():
    o, cur = [], []
    for i_, (a, b, w) in enumerate(WORDS):
        cur.append((a, b, w)); nx = WORDS[i_ + 1][2] if i_ + 1 < len(WORDS) else ""
        if re.search(r"[.?!,]$", w) and (len(cur) > 1 or w[-1] != ",") or len(cur) >= 4 and not re.search(r"[.?!,]$", nx) and w.lower() not in ("a", "the", "from", "an", "in", "of", "to", "and", "on", "by", "comes", "across", "still", "bit", "with", "off", "up") and left(b) >= (2 if len(" ".join(x[2] for x in cur)) > 24 else 3) and (len(cur) >= 5 or len(" ".join(x[2] for x in cur)) > 24): o.append(cur); cur = []
    if cur: o.append(cur)
    return [(p[0][0], (o[i + 1][0][0] if i + 1 < len(o) else p[-1][1] + .5), p[-1][1], " ".join(w for _, _, w in p).replace("'", "\u2019")) for i, p in enumerate(o)]
PH = phrases(); T_ROME = word("it", M["turn"]) - .05; T_GO = word("so", M["same"]) - .05; T_WEST = word("up", M["wind"]) - .05
QUIET = [(0, M["hook_end"] + .1), (M["same"] - .1, T_WEST - .1), (M["proof"] - .1, M["proof"] + .8), (T_ROME - .1, M["turn_end"] + .2), (M["print"] - .1, 99)]
def caption(im, t, y=1470):
    for a, n, e, s in PH:
        b = min(n, e + .5)
        if a - .06 <= t < b - .06 and not any(q0 <= a < q1 for q0, q1 in QUIET):
            k = ez(t, a - .06, a + .10); text(im, (W / 2, y + 10 * (1 - k)), s, int(min(54, 54 * 880 / font("Inter-Bold", 54).getlength(s))), PAPER, k, sh=1.)
def brand(im, a=.92): text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, a, sh=.7)
def title(im, L, a, y=300, size=122, step=116, sh=.9):
    for i, (s, c) in enumerate(L): text(im, (W / 2, y + i * step), s, size, c, a, face="Gloock-Regular", sh=sh)
def scrim(im, y, s, k): im *= 1 - (np.exp(-((np.arange(H, dtype=f) - y) / s) ** 2) * k)[:, None, None]
def deg(v): return (f"{round(v):+d}\u00b0C" if round(v) else "0\u00b0C").replace("-", "\u2212")
def far(v): return f"{round(v * 1.8 + 32)}\u00b0F".replace("-", "\u2212")
# ---------- the air: real temperature as colour, real wind as moving lines
STOP = [-45, -30, -18, -8, -2, 2, 6, 11, 18, 26]; ACOL = [(226, 240, 255), (176, 212, 255), (104, 160, 246), (62, 108, 208), (58, 78, 168), (104, 80, 140), (206, 112, 88), (255, 146, 78), (255, 164, 84), (255, 180, 100)]; AK = [.80, .74, .64, .50, .30, .10, .28, .46, .46, .40]
def tcol(T): return np.stack([np.interp(T, STOP, [c[i] for c in ACOL]) for i in range(3)], -1).astype(f)
@lru_cache(None)
def jan(): z = np.load(f"{HERE}/data/jan.npz"); return {k: z[k].astype(f) for k in z.files}
@lru_cache(None)
def beast(): z = np.load(f"{HERE}/data/beast.npz"); return {k: z[k].astype(f) for k in z.files}
def samp(g, box, la, lo): return cv2.remap(g, ((lo - float(box[0])) * 2).astype(f), ((float(box[3]) - la) * 2).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def air(im, cam, T, box, a, only=None):
    """Colour the ground by the temperature of the air over it. only: draw just the air colder than this."""
    if a <= .01: return
    q = 4; X, Y = np.meshgrid((np.arange(W // q) * q + q / 2 - W / 2) / cam.f, (cam.cy - np.arange(H // q) * q - q / 2) / cam.f); d, p, hit, b, cc, _ = G.sphere(cam, X, Y, 1.); la, lo = G.ll(p); v = samp(T, box, la.astype(f), lo.astype(f)); k = np.interp(v, STOP, AK).astype(f)
    if only is not None: k = np.where(v < only, k, 0) if False else k * (1 - G.S(v, only - 2.5, only + .5)).astype(f)
    vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f); k = k * hit * G.S(vis, .10, .34) * G.S(lo, box[0] + 1, box[0] + 7) * G.S(-lo, -box[1] + 1, -box[1] + 7) * G.S(la, box[2] + 1, box[2] + 6) * G.S(-la, -box[3] + 1, -box[3] + 4); c = tcol(v); up = lambda z: cv2.resize(z.astype(f), (W, H), interpolation=cv2.INTER_CUBIC)
    k = np.clip(up(k), 0, 1)[..., None] * a; c = up(c); lum = im.mean(-1, keepdims=True) / 255; im[:] = im * (1 - k) + c * (.42 + .95 * lum) * k
@lru_cache(None)
def lanes(n=430, m=46):
    """Lines that follow January's average wind. Direction is the data; the pace is evened out so weak winds can be seen."""
    z = jan(); r = np.random.default_rng(4); la = np.degrees(np.arcsin(r.uniform(math.sin(math.radians(28)), math.sin(math.radians(74)), n))).astype(f); lo = r.uniform(-168, 38, n).astype(f); P = []; b = z["box"]
    for _ in range(m):
        u, v, T = [samp(z[k], b, la[None], lo[None])[0] for k in ("u10", "v10", "t2m")]; s = np.hypot(u, v) + 1e-3; P.append(np.stack([la, lo, T, np.clip(s / 1.3, 0, 1)], 1)); st = .42 + .5 * np.clip(s / 6, 0, 1); la = np.clip(la + v / s * st, 20, 82); lo = lo + u / s * st / np.cos(np.radians(la))
    return np.stack(P, 1), r.random((n, 3))
def winds(im, cam, t, a, w=2.8):
    if a <= .01: return
    P, R = lanes(); L = {}; m = P.shape[1]
    for p, r in zip(P, R):
        u = (r[0] + t * (.24 + .12 * r[1])) % 1; h = u * (m + 14); i0, i1 = max(0, int(h) - 14), min(m, int(h) + 1)
        if i1 - i0 < 3: continue
        q = [cam.project(float(x[0]), float(x[1]), .004) for x in p[i0:i1]]; al = [((i0 + j - h + 15) / 15) ** 1.4 * z[2] * x[3] * (.55 + .45 * r[2]) for j, (z, x) in enumerate(zip(q, p[i0:i1]))]; T = float(p[min(i1, m) - 1][2]); c = tuple(int(v) for v in np.clip(tcol(np.array([T]))[0] * .55 + 118, 0, 255)); strokes_add(L, [z[:2] for z in q], al, w * (.8 + .5 * r[2]), c)
    strokes(im, L.get("l", []), 5, a)
@lru_cache(None)
def upwind(la, lo, n):
    """Follow January's average wind back from a place: where its air usually comes from."""
    z = jan(); o = [(la, lo)]
    for _ in range(n): u, v = [float(samp(z[k], z["box"], np.float32([[la]]), np.float32([[lo]]))[0, 0]) for k in ("u10", "v10")]; s = math.hypot(u, v) + 1e-3; la -= v / s * .3; lo -= u / s * .3 / math.cos(math.radians(la)); o.append((la, lo))
    return o[::-1]
def stream(im, cam, t, la, lo, n, t0, d, col, a):
    """That path, drawn growing towards the place, with light running along it."""
    if a <= .01 or t < t0: return
    o = upwind(la, lo, n); m = len(o); g = ez(t, t0, t0 + d); q = [cam.project(*p, .004) for p in o]; pts = [p[:2] for p in q]; al = [p[2] * float(np.clip((g * 1.06 - i / m) / .05, 0, 1)) * min(1, i / m * 5) for i, p in enumerate(q)]; pk = [x * ((i / m * 2.2 - t * .8) % 1) ** 4 for i, x in enumerate(al)]; strokes(im, [(pts, al, 10, col), (pts, [x * .8 for x in al], 4, (255, 255, 255)), (pts, pk, 11, (255, 255, 255))], 12, a)
def strokes_add(L, pts, al, w, c): L.setdefault("l", []).append((pts, al, w, c))
@lru_cache(None)
def tracks(n=330):
    """Air followed hour by hour through the wind of 20 to 27 February 2018, let go all over eastern Europe."""
    z = beast(); r = np.random.default_rng(9); la, lo = r.uniform(36, 70, n).astype(f), r.uniform(0, 62, n).astype(f); P = []
    for h in range(0, 186):
        k = min(h / 3, 62.99); i = int(k); w = k - i; u, v, T = [samp(z[q][i] * (1 - w) + z[q][i + 1] * w, z["box"], la[None], lo[None])[0] for q in ("u10", "v10", "t2m")]; P.append(np.stack([la, lo, T], 1)); la = la + v * 1.4 * 3600 / 111000; lo = lo + u * 1.4 * 3600 / 111000 / np.cos(np.radians(la)); new = r.random(n) < .012; la = np.where(new, r.uniform(36, 70, n), la).astype(f); lo = np.where(new, r.uniform(0, 62, n), lo).astype(f)
    return np.stack(P, 1), r.random(n)
@lru_cache(None)
def source():
    """The path back from Rome, 06 UTC on 26 February, through the same wind (1.4 times the 10 m wind)."""
    z = beast(); la, lo, h = 41.9, 12.5, 150.; o = [(la, lo, h)]
    while h > 6:
        k = h / 3; i = int(k); w = k - i; u, v = [float(samp(z[q][i] * (1 - w) + z[q][i + 1] * w, z["box"], np.float32([[la]]), np.float32([[lo]]))[0, 0]) for q in ("u10", "v10")]; la -= v * 1.4 * 3600 / 111000; lo -= u * 1.4 * 3600 / 111000 / math.cos(math.radians(la)); h -= 1; o.append((la, lo, h))
    from scipy.ndimage import gaussian_filter1d
    q = np.array(o[::-1]); e = q.copy(); e[:, 0], e[:, 1] = gaussian_filter1d(q[:, 0], 7), gaussian_filter1d(q[:, 1], 7); k = np.clip((len(q) - 1 - np.arange(len(q))) / 14, 0, 1)[:, None]; return e * k + q * (1 - k)
CUR = [np.array(c, float) for c in ([(25.5, -79.8), (29.5, -79.5), (34.2, -75), (37.8, -68), (41, -57), (44.5, -45.5), (48.5, -34), (52.6, -22.5), (56, -13), (59.2, -5.5), (62.8, 1.8), (66.5, 9.5)], [(27.5, -79.2), (33, -76.2), (37, -69), (40.2, -58.5), (43.5, -46.8), (47.2, -34.5), (50, -23), (51.5, -13)])]
@lru_cache(None)
def cur():
    from scipy.interpolate import PchipInterpolator
    return [np.stack([PchipInterpolator(np.arange(len(c)), c[:, k])(np.linspace(0, len(c) - 1, 90)) for k in (0, 1)], 1) for c in CUR]
def current(im, cam, t, head, a):
    if a <= .01: return
    L = []
    for i, c in enumerate(cur()):
        pts, al, pk = [], [], []
        for k, (la, lo) in enumerate(c): u = (lo + 80) / 90; x, y, v = cam.project(la, lo, .001); pts.append((x, y)); on = v * float(np.clip((head - u) / .06, 0, 1)); q = (k / 89 * 2.4 - t * .55 - i * .29) % 1; al.append(on * .6); pk.append(on * q ** 3)
        L += [(pts, al, 7., (255, 120, 70)), (pts, pk, 9., (255, 226, 160))]
    strokes(im, L, 12, a)
# ---------- photographs, held above the map by a line to their dot
@lru_cache(None)
def photo(n): return cv2.imread(f"{HERE}/data/{n}.jpg")[..., ::-1].astype(f)
def pic(n, cx, cy, w, ow, oh):
    p = photo(n); k = w / ow; X = np.float32([[k, 0, cx - k * (ow - 1) / 2], [0, k, cy - k * (oh - 1) / 2]]); return cv2.warpAffine(cv2.GaussianBlur(p, (0, 0), .42 * k) if k > 1.15 else p, X, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
@lru_cache(None)
def round_mask(w, h, r=26): m = Image.new("L", (w * 4, h * 4), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), r * 4, fill=255); return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(f) / 255
def card(im, src, cx, cy, w, h, col, tag, a, xy, live=0., temp=None, ts=104):
    if a <= .01: return
    cy = cy + 26 * (1 - a); top = int(round(cy - h / 2)); lft = int(round(cx - w / 2))
    if xy: x, y = xy; strokes(im, [([(cx, top + h), (cx, top + h + 22), (x, y - 40)], [a, a], 3, col)], 4, .9)
    m = round_mask(w, h); sh = np.zeros((H, W), f); sh[top:top + h, lft:lft + w] = m; sh = cv2.GaussianBlur(sh, (0, 0), 20); im *= 1 - sh[..., None] * .55 * a
    e = round_mask(w + 8, h + 8, 30)[..., None] * a; r = im[top - 4:top + h + 4, lft - 4:lft + w + 4]; r *= 1 - e; r += e * A(*col)
    p = pic(src[0], src[1], src[2], src[3] * (1 - .05 * live), w, h); g = np.linspace(0, 1, h, dtype=f)[:, None, None]; p = np.clip(p * (1 - (.62 if tag else 0) * np.clip((g - .56) / .30, 0, 1)), 0, 255); k = m[..., None] * a; r = im[top:top + h, lft:lft + w]; r *= 1 - k; r += k * p
    if temp is not None: text(im, (cx, top + h - 104), deg(temp), ts, WARM if temp > -.5 else COLD, a, sh=1.)
    text(im, (cx, top + h - 36), tag, 36, PAPER, a, sh=1.)
def ring(im, x, y, q, r=34, col=(1, .86, .56)):
    if q <= .01: return
    Y, X = np.ogrid[:H, :W]; im += (np.exp(-((np.hypot(X - x, Y - y) - r) / 3.4) ** 2) * 160 * q)[..., None].astype(f) * A(*col)
def parallel(im, cam, la, a, a0=-150, a1=40, w=2.4, c=(244, 190, 112)):
    if a > .01: strokes(im, [(q, [.95] * len(q), w, c) for q in seg(cam, la, a0, a1, 260)], 5, a)
def label(im, cam, la, lo, name, side, col, a, size=46, dx=30, dy=0, sub=None):
    x, y, v = cam.project(la, lo)
    if v and a > .01:
        dot(im, x, y, 10, col, a); s = 1 if side == "l" else -1; text(im, (x + dx * s, y + dy), name, size, col, a, side, sh=1.)
        if sub: text(im, (x + dx * s, y + dy + size * .98), sub, int(size * .74), PAPER, a, side, sh=1.)
# ---------- moves
NY, LAND = (40.713, -74.006), word("across", M["slide"]) + .30; BACK, HOME_T = M["same"] - .10, T_GO + .55; S0 = -27.
def slide(t):
    if t < BACK: u = min(max((t + .4) / (LAND + .4), 0), 1); u0 = .4 / (LAND + .4); k = lambda v: 1 - (1 - v) ** 1.9; return S0 + (SL - S0) * (k(u) - k(u0)) / (1 - k(u0))
    return SL * (1 - ez(t, BACK, HOME_T))
CUTS = [M["proof"] - .12, M["turn"] - .16]
CAM = [(0, 46, -43, 1.42, 1165, 2), (M["hook_end"], 46.5, -48, 1.36, 1160, 3), (LAND, 47, -70, 1.12, 1165, 6), (M["nice"] + .7, 43.4, -78.4, .86, 1230, 6), (M["nice_end"], 43.6, -78.8, .82, 1230, 6), (M["golf"] + .8, 55.6, -86.6, .86, 1230, 6), (M["golf_end"], 55.8, -87.2, .82, 1230, 6), (M["surf"] + .9, 67.4, -72.8, .86, 1230, 4), (M["surf_end"] + .1, 67.6, -72.9, .82, 1230, 4),
       (HOME_T, 50, -36, 1.50, 1120, 2), (M["same_end"], 50, -37, 1.47, 1120, 2), (T_WEST + .5, 50, -46, 1.40, 1120, 2), (word("toronto", M["wind"]) + .3, 50, -88, 1.12, 1130, 3), (M["wind_end"] + .1, 50, -84, 1.10, 1130, 3), (word("ocean", M["ocean"]) + .5, 50, -24, 1.16, 1130, 3), (M["ocean_end"] - 2.2, 50, -22, 1.14, 1130, 3), (M["ocean_end"] + .2, 47, -36, 1.28, 1130, 3)]
CAMV = [(CUTS[0], 49, -106, 1.16, 1190, 4), (word("vancouver") + .5, 48.6, -119, .96, 1230, 5), (M["proof_end"] + .3, 48.6, -120, .90, 1230, 5)]
CAMB = [(CUTS[1], 52, 30, .92, 1130, 4), (T_ROME - .2, 47.6, 19.5, .90, 1180, 4), (T_ROME + 1.2, 43.6, 13.4, .72, 1330, 4), (END + .4, 43.4, 13.2, .69, 1330, 4)]
def hold(keys, t):
    if t <= keys[0][0]: return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if t < b[0]: k = max(0, ez(t, a[0], b[0]) * .78 + (t - a[0]) / (b[0] - a[0]) * .22); return tuple(p + (q - p) * k for p, q in zip(a[1:], b[1:]))
    return keys[-1][1:]
def camera(keys, t): la, lo, z, cy, ti = hold(keys, t); return G.Cam(la, lo, z, 42, cy, ti)
# ---------- the three landings
B = ("lands", "up", "slide")
STOPS = [  # mark, place, how it is said, home photo, tag, where it lands, photo, tag, when: name, landing, first card, second card
    dict(k="nice", at="Nice", name="Nice", src=("lemons", 1500, 1000, 1750), tag="French Riviera", there="Toronto", src2=("toronto", 1010, 980, 1500), tag2="Toronto", side="r", t=(M["nice"] - .05, word("lands", M["nice"]) - .05, M["nice"] + .10, word("the", word("january", M["nice"])) - .05)),
    dict(k="golf", at="St Andrews", name="St Andrews", src=("golf", 1180, 560, 1050), tag="St Andrews", there="Hudson Bay", src2=("bear", 1420, 1250, 1850), tag2="Hudson Bay", side="l", t=(M["golf"] - .05, word("up", M["golf"]) - .05, M["golf"] + .10, word("where", M["golf"]) + .05)),
    dict(k="surf", at="Unstad", name="Lofoten", src=("surf", 740, 1018, 610), tag="Lofoten, Norway", there="Baffin Island", src2=("ice", 960, 860, 1050), tag2="Baffin Island", side="l", t=(M["surf"] - .05, word("slide", M["surf"]) - .05, word("people", M["surf"]) - .05, word("sea's", M["surf"]) - .15))]
CX, CY, CW, CHH = (285, 795), 690, 494, 500
def stops(im, cam, s, t):
    k = max(win(t, S["t"][0], (STOPS[i + 1]["t"][0] if i < 2 else BACK) + .1, .4, .3) for i, S in enumerate(STOPS))
    if k > .01: scrim(im, 300, 270, .55 * k)
    for i, S in enumerate(STOPS):
        n0, n1, c0, c1 = S["t"]; e = (STOPS[i + 1]["t"][0] if i < 2 else BACK + .05); a = win(t, n0, e, .3, .22)
        if a <= .01: continue
        la, lo = P[S["at"]]["at"]; x, y, _ = cam.project(la, lo + s); b, c, d = [win(t, z, e, .28, .22) for z in (n1, c0, c1)]; u = (t - n0) / (e - n0); h, v = P[S["at"]]["jan"], P[S["at"] + ">"]["jan"]
        parallel(im, cam, la, .5 * a, -150, 10, 2.); ring(im, x, y, a, 34 + 5 * math.sin(t * 5))
        card(im, S["src"], CX[0], CY, CW, CHH, GOLD, S["tag"], c, (x, y), u, h); card(im, S["src2"], CX[1], CY, CW, CHH, COLD, S["tag2"], d, (x, y), u, v)
        dot(im, x, y, 11, GOLD, a); text(im, (x - 52, y + 8), S["name"], 56, GOLD, a, "r", sh=1.); text(im, (x + 52, y + 8), S["there"], 56, COLD, b, "l", sh=1.)
        z = round(h) - round(v); g = d * ez(t, c1 + .25, c1 + .55); title(im, ((f"{z}\u00b0C colder.", COLD),), g, 290, 128); text(im, (W / 2, 386), f"That\u2019s {round((h - v) * 1.8)}\u00b0F. January averages, 1991 to 2020", 34, PAPER, g, sh=1.)
def atlantic(t):
    s = slide(t); cam = camera(CAM, t); w = win(t, T_GO + .5, CUTS[0] + 1, 1.0, .3); im = G.earth(t, cam, s, 0., 0., outline=1 - .55 * ez(t, HOME_T, HOME_T + 1.2)); air(im, cam, jan()["t2m"], jan()["box"], w * .92)
    # the slide
    o = 1 - ez(t, M["nice"] - .35, M["nice"] + .05)
    if o > .01:
        r = P["Rome"]["at"]; parallel(im, cam, r[0], o * .85, -110, 14, 2.6); nx, ny, _ = cam.project(*NY); x, y, _ = cam.project(r[0], r[1] + s); k = ez(t, LAND - .9, LAND - .4); dot(im, nx, ny, 11, COLD, o); text(im, (nx - 26, ny + 44), "New York", 50, COLD, o, "m" + "m", sh=1.); text(im, (nx - 26, ny + 92), "40.7\u00b0 north", 34, PAPER, o, sh=1.)
        dot(im, x, y, 12, GOLD, o); xr = min(x + 30, W - 36 - font("Inter-Bold", 34).getlength("41.9\u00b0 north")); text(im, (xr, y - 46), "Rome", 58, GOLD, o, "l", sh=1.); text(im, (xr, y - 98), "41.9\u00b0 north", 34, PAPER, o, "l", sh=1.)
        g = t - LAND + .12
        if 0 < g < 1.2: Y, X = np.mgrid[:H, :W].astype(f); im += (np.exp(-((np.hypot(X - x, Y - y) - 30 - 420 * g ** .6) / (22 + 50 * g)) ** 2) * 85 * (1 - ez(g, 0, 1.15)))[..., None] * A(1, .80, .56)
        title(im, (("Rome is", PAPER), ("further north", GOLD), ("than New York.", PAPER)), 1 - ez(t, M["slide"] - .1, M["slide"] + .25), TOP, 124, 118); title(im, (("So who", PAPER), ("freezes?", COLD)), win(t, word("see", M["slide"]) - .1, M["nice"] - .05, .25, .2), 290, 128, 124)
    stops(im, cam, s, t)
    # the question, then the wind
    a = win(t, M["same"] - .05, CUTS[0] + 1, .5, .3); up = a * (1 - ez(t, M["ocean_end"] + .1, M["ocean_end"] + .3) * 0)
    if a > .01:
        scrim(im, 300, 260, .4 * a)
        for n, th, tv in (("Nice", "Toronto", "r"), ("St Andrews", "Hudson Bay", "r")):
            la, lo = P[n]["at"]; q = a * ez(t, HOME_T - .3, HOME_T + .3); parallel(im, cam, la, q * .7, lo + SL, lo, 2.4)
            for lo2, v, nm, sd in ((lo + SL, P[n + ">"]["jan"], th, "l"), (lo, P[n]["jan"], n, "r")):
                x, y, vis = cam.project(la, lo2); p_ = G.vec(la, lo2); e_ = cam.c - p_; fc = float(G.S(e_ @ p_ / np.linalg.norm(e_), .30, .48))
                if vis and fc > .01: q_ = q * fc; c = WARM if v > 0 else COLD; dot(im, x, y, 10, c, q_); wide = max(font("Inter-Bold", 58).getlength(deg(v)[:-1]), font("Inter-Bold", 34).getlength(nm)); xx = min(max(x + (22 if sd == "l" else -22), 24 if sd == "l" else 24 + wide), W - 24 - wide if sd == "l" else W - 24); text(im, (xx, y - 40), deg(v)[:-1], 58, c, q_, sd, sh=1.); text(im, (xx, y - 86), nm, 34, PAPER, q_, sd, sh=1.)
        title(im, (("Same latitudes.", PAPER), ("Same winter sun.", GOLD)), win(t, M["same"], T_GO + .02, .25, .2), 280, 112, 116); title(im, (("So what\u2019s", PAPER), ("going on?", GOLD)), win(t, T_GO, M["wind"] + .02, .2, .2), 280, 128, 122)
        winds(im, cam, t, ez(t, M["wind"] - .1, M["wind"] + .7)); title(im, (("It\u2019s the wind.", PAPER),), win(t, M["wind"], word("toronto", M["wind"]) - .3, .2, .3), 300, 136)
        end = CUTS[0] + 1; tw, to = word("toronto", M["wind"]), word("comes", M["ocean"])
        for n, k in (("Nice>", 92), ("St Andrews>", 62)): stream(im, cam, t, *P[n]["at"], k, tw - .1, 1.8, (110, 170, 255), 1.)
        for n, k in (("St Andrews", 150),): stream(im, cam, t, *P[n]["at"], k, to - .1, 1.8, (255, 140, 70), 1.)
        title(im, (("Off  frozen land", COLD),), win(t, word("toronto", M["wind"]) - .1, M["ocean"], .3, .25), 300, 116); g = win(t, word("comes", M["ocean"]) - .1, CUTS[0] + .2, .3, .2); r = word("with", M["ocean"]); title(im, (("Off  a warm sea", WARM),), g * (1 - ez(t, r - .2, r + .1)), 300, 116); title(im, (("Plus the Gulf  Stream", WARM),), win(t, r, CUTS[0] + .1, .3, .2), 300, 100)
        current(im, cam, t, np.interp(t, [r - .1, M["ocean_end"]], [0, 1.1]), win(t, r - .1, CUTS[0] + .3, .3, .2))
    return im
def pacific(t):
    cam = camera(CAMV, t); im = G.earth(t, cam); a0 = CUTS[0]; air(im, cam, jan()["t2m"], jan()["box"], .88); winds(im, cam, t, 1.); v = P["Vancouver"]; tv = word("vancouver") - .05; k = ez(t, tv, tv + .3); x, y, _ = cam.project(*v["at"]); scrim(im, 300, 270, .55)
    q = word("paris", M["proof"]) - .15; p = win(t, q, M["proof_end"] + .5, .3, .3); parallel(im, cam, P["Paris"]["at"][0], p * .9, -150, -60, 2.4); xp, yp, _ = cam.project(P["Paris"]["at"][0], cam_lon(cam) + 9); text(im, (980, yp + 34), "Paris\u2019s latitude", 38, GOLD, p, "r", sh=1.)
    ring(im, x, y, k, 34 + 5 * math.sin(t * 5), (.7, .86, 1)); c = ez(t, word("palm") - .55, word("palm") - .2); card(im, ("palms", 1000, 1560, 1950), W / 2, CY, 700, CHH, WARM, "Vancouver, January average", c, (x, y), min(1, (t - tv) / 6), v["jan"], 110); dot(im, x, y, 11, PAPER, k); text(im, (x + 50, y - 34), "Vancouver", 58, PAPER, k, "l", sh=1.)
    title(im, (("Want proof?", GOLD),), win(t, a0 + .05, tv + .05, .15, .25), 300, 140); w = word("but", M["proof"]) - .05; title(im, (("Further north", GOLD), ("than Paris.", PAPER)), win(t, word("further", M["proof"]) - .1, w, .25, .2), 280, 116, 114); title(im, (("Wind off", PAPER), ("an ocean, too.", WARM)), win(t, w, word("palm") - .55, .25, .2), 280, 116, 114); title(im, (("Off the ocean.", PAPER), ("So: palm trees.", WARM)), ez(t, word("palm") - .55, word("palm") - .25), 250, 96, 100); return im
def cam_lon(cam): return math.degrees(math.atan2(cam.c[1], cam.c[0]))
def day(t): return np.interp(t, [CUTS[1], T_ROME + .3, END + .5], [22., 26.25, 26.5])
def turned(t):
    """22 to 26 February 2018, hour by hour: real wind, real cold, and the path the air over Rome had taken."""
    cam = camera(CAMB, t); im = G.earth(t, cam, outline=.35); z = beast(); h = (day(t) - 20) * 24; k = min(h / 3, 62.9); i = int(k); w = k - i; T = z["t2m"][i] * (1 - w) + z["t2m"][i + 1] * w; air(im, cam, T, z["box"], .95, 1.); P_, R = tracks(); L = []; j = int(h); fr = h - j; lo_ = max(0, j - 11)
    for p, r in zip(P_[:, lo_:j + 2], R):
        d = np.abs(np.diff(p[:, 1])) + np.abs(np.diff(p[:, 0])); b = np.flatnonzero(d > 2.5); p = p[b[-1] + 1:] if len(b) else p
        if len(p) < 3: continue
        p = p.copy(); p[-1, :2] = p[-2, :2] + (p[-1, :2] - p[-2, :2]) * fr; q = [cam.project(float(a_[0]), float(a_[1]), .004) for a_ in p]; n = len(q); c = tuple(int(v) for v in np.clip(tcol(p[-1:, 2])[0] * .5 + 126, 0, 255)); L.append(([z_[:2] for z_ in q], [((m + 1) / n) ** 1.5 * z_[2] * (.5 + .5 * r) for m, z_ in enumerate(q)], 2.4 + r, c))
    strokes(im, L, 5, .95); S_ = source(); hh = h; q = [(cam.project(a_, b_, .006), c_) for a_, b_, c_ in S_[::2]]; pts = [z_[0][:2] for z_ in q]; al = [z_[0][2] * float(np.clip((hh - z_[1]) / 5, 0, 1)) for z_ in q]; g = 1 - .3 * ez(t, T_ROME, T_ROME + .5); strokes(im, [(pts, al, 11, (90, 150, 255)), (pts, al, 5, (240, 248, 255))], 12, g)
    hd = [p for p, a_ in zip(pts, al) if a_ > .5]
    if hd: dot(im, *hd[-1], 13, COLD, g)
    x, y, v = cam.project(41.9, 12.5); scrim(im, 300, 260, .5); r0 = CUTS[1]; pin = ez(t, r0 + .3, r0 + .7); dot(im, x, y, 11, GOLD, pin); text(im, (x - 30, y + 6), "Rome", 54, GOLD, pin, "r", sh=1.); rx, ry, rv = cam.project(56.6, 32.5); text(im, (min(rx, 860), ry), "Russia", 60, PAPER, rv * win(t, word("frozen", M["turn"]) - .3, T_ROME + .3, .3, .4), sh=1.)
    d = day(t); n = ez(t, T_ROME - .05, T_ROME + .25); text(im, (W / 2, 262), f"{int(d)} February 2018", 56, PAPER, ez(t, r0 + .1, r0 + .4), sh=1.); title(im, (("The wind turns round.", COLD),), win(t, r0 + .1, T_ROME, .3, .2), 352, 90); title(im, (("Snow. In Rome.", PAPER),), n, 366, 124)
    c = ez(t, T_ROME, T_ROME + .32); card(im, ("roma", 1000, 480, 1760), W / 2, 760, 980, 560, GOLD, "", c, (x, y), min(1, (t - T_ROME) / 3)); flakes(im, t, c); return im
@lru_cache(None)
def fl(): return np.random.default_rng(12).random((150, 5))
def flakes(im, t, a):
    if a <= .01: return
    lay = np.zeros((H, W), np.uint8)
    for x, y, z, p, q in fl(): yy = 480 + (y * 560 + t * (70 + 110 * z)) % 560; xx = 50 + (x * 980 + 16 * math.sin(t * 1.3 + p * 6) + t * 26) % 980; e = min(1, (yy - 480) / 40, (1040 - yy) / 40, (xx - 50) / 30, (1030 - xx) / 30); cv2.circle(lay, (int(xx * 16), int(yy * 16)), int((2 + 3.6 * z) * 16), int(max(0, e) * (150 + 105 * q)), -1, cv2.LINE_AA, 4)
    l = cv2.GaussianBlur(lay, (0, 0), 1.2).astype(f)[..., None] / 255 * a * .92; im *= 1 - l; im += l * 252
SCENES = [atlantic, pacific, turned]; TOP = 262
def scene(t):
    i = sum(t >= c for c in CUTS); b = .30
    if i and t < CUTS[i - 1] + b: k = ez(t, CUTS[i - 1], CUTS[i - 1] + b); return SCENES[i - 1](t) * (1 - k) + SCENES[i](t) * k
    return SCENES[i](t)
def cover():
    globals().update(TOP=340); im = scene(.55); text(im, (W / 2, 1562), "warmsector.com", 31, PAPER, .92, sh=.7); return np.clip(im, 0, 255).astype(np.uint8)
def frame(t):
    im = scene(t); caption(im, t); brand(im); g = np.random.default_rng(int(t * FPS)).normal(0, 1.5, (H // 2, W // 2, 1)).astype(f); im += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]; return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cv2.setNumThreads(4); import numba; numba.set_num_threads(min(5, numba.config.NUMBA_NUM_THREADS))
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
