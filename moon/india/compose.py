"""compose.py: words, town labels and the print ending over the globe plates from film.py (India). Silent; finish.py adds the sound.
    py india/compose.py --stills OUT PLATEDIR | --part i n PLATEDIR OUT | --cover PLATE.jpg"""
import glob, json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.join(HERE, ".."); sys.path[:0] = [HERE, UP]; ROOT = os.path.abspath(os.path.join(HERE, "../../../..")); FF = imageio_ffmpeg.get_ffmpeg_exe(); W, H, FPS = 1080, 1920, 30
GL = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf"); IB = os.path.join(ROOT, "studio/jobs/history/fonts/static/Inter-Bold.ttf"); _f = os.path.join(UP, "fonts"); GL, IB = (GL, IB) if os.path.exists(GL) else (os.path.join(_f, "Gloock-Regular.ttf"), os.path.join(_f, "Inter-Bold.ttf")); PEARL, HONEY, INK = (246, 250, 255), (255, 206, 128), (20, 34, 52)
WORDS = os.path.join(HERE, "words.json")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
def words(): w = json.load(open(WORDS)); return w["words"] if isinstance(w, dict) else w
import film as M, moonsky as S, moonball as B  # noqa: E401,E402
@lru_cache(1)
def _clip(): return cv2.VideoCapture(os.path.join(HERE, "ending.mp4"))
_at = [-1, None]
def print_shot(u):
    """The print ending, from ending.mp4: the clean moving picture that finish.py --ending makes."""
    k = min(int(round(max(u, 0) * FPS)), int(_clip().get(7)) - 1)
    if k < _at[0]: _clip().set(1, 0); _at[0] = -1
    while _at[0] < k: _at[1] = _clip().read()[1]; _at[0] += 1
    return cv2.cvtColor(_at[1], cv2.COLOR_BGR2RGB)
TM = M.TM; l1, l2, l3, l4, l5, l7 = M.l1, M.l2, M.l3, M.l4, M.l5, M.l6; DUR = TM["end"]
def ez(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def win(t, a, b, f=.35): return ez((t - a) / f) * ez((b - t) / f)
@lru_cache(None)
def font(p, s): return ImageFont.truetype(p, s)
@lru_cache(300)
def label(s, path, size, col, blur=16, dark=170):
    f = font(path, size); a, d = f.getmetrics(); p = blur * 3; m = Image.new("L", (int(f.getlength(s)) + 1 + 2 * p, a + d + 2 * p), 0); ImageDraw.Draw(m).text((p, p), s, font=f, fill=255); sh = np.clip(np.asarray(m.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255 * 1.5, 0, 1) * dark / 255; m = np.asarray(m, np.float32) / 255; return np.array(col, np.float32) * m[..., None] + np.array((4, 16, 30), np.float32) * (sh * (1 - m))[..., None], m + sh * (1 - m)
def put(im, L, cx, cy, a):
    if a <= .003: return
    rgb, al = L; h, w = al.shape; x, y = cx - w / 2, cy - h / 2; ix, iy = math.floor(x), math.floor(y); A = np.float32([[1, 0, x - ix], [0, 1, y - iy]]); rgb = cv2.warpAffine(rgb, A, (w + 1, h + 1)); al = cv2.warpAffine(al, A, (w + 1, h + 1)); h, w = al.shape; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 > x0 and y1 > y0: s = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - al[s][..., None] * a) + rgb[s] * a
def line(im, s, y, size, a, path=IB, col=PEARL, **k): a > .003 and put(im, label(s, path, size, col, **k), W / 2, y, a)
def pm(s):
    """Clock time to the nearest five minutes: 17:19 -> 5:20pm."""
    h, m = map(int, s.split(":")); m = 5 * int((h * 60 + m) / 5 + .5); h, m = divmod(m, 60); return f"{h % 12 or 12}:{m:02d}{'am' if h < 12 else 'pm'}"
TOWN = M.TOWN
def when(n):
    """Film time at which the line reaches a place."""
    T = np.arange(M.DOWN + .3, l4 + .7, 1 / 60); h = np.array([M.hours(t, 1) for t in T]); k = np.argmax(h >= TOWN[n]["h"]); return float(T[k])
#        town            side dx  dy  big   (side: +1 the words sit right of the dot, -1 left, 0 centred under)
SPOT = [("Kolkata", 1, -64, 96, 1), ("Delhi", -1, 0, 0, 1), ("Chennai", 1, 0, 0, 0), ("Hyderabad", 1, -10, -10, 0), ("Bengaluru", -1, 0, 30, 0), ("Mumbai", -1, 8, 0, 1)]
LAST = l4 - .05; W_ = {n: when(n) for n, *_ in SPOT}; END = {}
PINS = [(n, sd, dx, dy, big, W_[n], END.get(n, LAST)) for n, sd, dx, dy, big in SPOT]
@lru_cache(None)
def mini(r):
    """A small honey full Moon with a soft glow, as colour and alpha."""
    n = r * 8 + 1; c = n // 2; y, x = np.mgrid[:n, :n].astype(np.float32) - c; d = np.hypot(x, y); m = np.clip(r + .5 - d, 0, 1); fc = np.clip(B.draw(np.zeros((n, n, 3), np.float32), c, c, r, tint=.62, glow=0, roll=-52) * 1.12, 0, 255); g = np.exp(-np.maximum(d - r, 0) / (r * .62)) * .62 * np.clip((c - d) / r, 0, 1); al = m + g * (1 - m)
    return (fc * m[..., None] + np.array(HONEY, np.float32) * (g * (1 - m))[..., None]).astype(np.float32), al.astype(np.float32)
@lru_cache(None)
def glow(r): n = r * 14 + 1; y, x = np.mgrid[:n, :n].astype(np.float32) - n // 2; g = np.exp(-(np.hypot(x, y) / (r * 2.7)) ** 2) * .8; return np.array(HONEY, np.float32) * g[..., None], g
def moonrise(im, x, y, big, u, a):
    """The Moon comes up at a town: it lifts into place and its glow swells, then settles. u = seconds since."""
    r = 23 if big else 17; k = ez(u / .9); put(im, glow(r), x, y, a * (k * math.exp(-max(u - .7, 0) / .8) + .12)); put(im, mini(r), x, y + 24 * (1 - k), a * ez(u / .35))
BOXES = []                                                                                       # what was drawn, for the overlap check
def pins(im, t):
    BOXES.clear(); cam = None
    for n, sd, dx, dy, big, a, b in PINS:
        w = win(t, a, b, .3)
        if w <= .003: continue
        cam = cam or M.cam(t, 1); v = TOWN[n]; x, y, ok = S.project(cam, S.pt(v["lat"], v["lon"]))
        if not ok or not -40 < x < W + 40: continue
        z1, z2 = (42, 62) if big else (32, 42); A, B_ = label(n, IB, z1, PEARL, 11, 235), label(pm(v["best"]), IB, z2, HONEY, 12, 235); wd = [L[1].shape[1] - 2 * p for L, p in ((A, 33), (B_, 36))]; tw = max(wd); far = x + dx + sd * (34 + tw); e = float(np.clip(((W - 34 - far) if sd > 0 else (far - 34)) / 30, 0, 1)) * float(np.clip((x - 20) / 30, 0, 1)) * float(np.clip((W - 20 - x) / 30, 0, 1)); w *= e
        if w <= .003: continue
        moonrise(im, x, y, big, t - a, w)
        g = (z1 + z2) * .30
        for L, q, k in ((A, wd[0], -1), (B_, wd[1], 1)): put(im, L, x + dx + sd * (34 + q / 2), y + dy + k * g + (4 if k > 0 else -4), w)
        x0 = x + dx + (34 if sd > 0 else -34 - tw); BOXES.append((n, x0, y + dy - g - z1 * .62, x0 + tw, y + dy + g + z2 * .62, w, x, y))
SHOWN = {"Tonight, the closest supermoon", "The best view?", "About an hour after sunset.", "Look low in the east.", "It's closest to Earth at two in the afternoon,", "Send this to someone who'd want to see it."}     # already on screen in the titles, so not repeated small
def caps():
    if not os.path.exists(WORDS): return []
    w, out, cur = words(), [], []
    for i, x in enumerate(w):
        cur.append(x); s = " ".join(q[2] for q in cur); gap = i + 1 < len(w) and w[i + 1][0] - x[1] > .45
        if s[-1] in ".?!" or s == "Tonight, the closest supermoon" or gap or len(s) > 44 or (s[-1] == "," and len(s) > 20): out.append([cur[0][0] - .05, cur[-1][1] + .35, s]); cur = []
    if cur: out.append([cur[0][0] - .05, cur[-1][1] + .35, " ".join(q[2] for q in cur)])
    for p_, q_ in zip(out, out[1:]): p_[1] = min(p_[1], q_[0] - .01)
    return [c for c in out if c[0] < l7 + 2.4 and c[2] not in SHOWN]                                                   # the last lines are the title on the wall
CAPS = caps(); GET = next((a for a, _, s in reversed(words()) if s == "Get"), l7 + 3) - .05          # the closing words appear as they are spoken
# ---- where the sky looks clearest: soft glows only, no areas with edges (clear.json: latitude, longitude, size in degrees, group)
CLR = json.load(open(os.path.join(HERE, "clear.json"))); AMBER = np.array((255, 200, 104), np.float32)
#         side, dx, dy from the town
NAME = {"Delhi": (1, 0, -40, 0), "Mumbai": (-1, 0, 0, 0), "Hyderabad": (1, 0, 30, 1)}
@lru_cache(None)
def glows():
    cam = M.cam(M.CL + 1, 3); y, x = np.mgrid[:H, :W].astype(np.float32); o = [np.zeros((H, W), np.float32) for _ in range(2)]
    for la, lo, r, g in CLR["glow"]: p, q = S.project(cam, S.pt(la, lo))[:2], S.project(cam, S.pt(la + r, lo))[:2]; o[g] = 1 - (1 - o[g]) * (1 - .8 * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * (.86 * math.dist(p, q)) ** 2)))
    return [np.clip(cv2.GaussianBlur(a, (0, 0), 30) * 1.12, 0, 1)[..., None] for a in o], {k: S.project(cam, S.pt(M.TOWN[k]["lat"], M.TOWN[k]["lon"]))[:2] for k in NAME}
def clearmap(im, t):
    a = ez((t - M.CL + .45) / .9) * ez((l5 - .3 - t) / .5)
    if a <= .003: return
    G, xy = glows(); L = [ez((t - q) / 1.1) for q in CLR["at"]]; g = np.maximum(G[0] * L[0], G[1] * L[1]) * a; br = 1 + .08 * math.sin(t * 2.2); im[:] = im * (1 - .82 * g) + np.array((255, 190, 98), np.float32) * g * .84 * br
    for k, (sd, dx, dy, w) in NAME.items():
        w = a * L[w]
        if w <= .003: continue
        T_ = label(k, IB, 46, PEARL, 11, 235); x, y = xy[k]; put(im, glow(17), x, y, .5 * w); put(im, mini(17), x, y, w); put(im, T_, x + dx + sd * (32 + (T_[1].shape[1] - 66) / 2), y + dy, w)
COAST = json.load(open(os.path.join(HERE, "coast.json")))
@lru_cache(None)
def edges():
    """Coastline pieces only, as points on the globe. No borders are drawn anywhere in this film."""
    A, B_ = np.concatenate([np.array(r_)[:-1] for r_ in COAST]), np.concatenate([np.array(r_)[1:] for r_ in COAST])
    def xyz(p): lo, la = np.radians(p[:, 0]), np.radians(p[:, 1]); return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return xyz(A), xyz(B_)
def outline(im, t):
    """The coast, one weight everywhere, over the globe."""
    i, j, u = M.mix(t); A, B_ = edges()
    for k in (0, 1, 3):
        w = (1 - u) if i == k else u if j == k else 0
        if w <= .003: continue
        c, R_, U, F, f, cy = M.cam(t, k); P = []
        for V in (A, B_): q = V - c; z = q @ F; P.append(np.stack([W / 2 + f * (q @ R_) / z, cy - f * (q @ U) / z], 1))
        ok = ((c - A) * A).sum(1) > .004; S_ = (np.stack(P, 1)[ok] * 16).round().astype(np.int32); m = np.zeros((H, W), np.uint8); cv2.polylines(m, list(S_), False, 255, 3, cv2.LINE_AA, 4); q = m.astype(np.float32)[..., None] / 255 * .66 * w; im[:] = im * (1 - q) + np.array((206, 240, 246), np.float32) * q
def overlay(im, t):
    im = im.astype(np.float32); yy = np.arange(H, dtype=np.float32)[:, None, None]; sh = .34 * np.clip((yy - 1180) / 480, 0, 1) + .30 * np.clip((620 - yy) / 420, 0, 1); im = im * (1 - sh) + np.array((3, 12, 26), np.float32) * sh; outline(im, t); clearmap(im, t); line(im, "warmsector.com", 214, 32, 1, blur=10, dark=150)
    a = 1 - ez((t - l2 + .55) / .35)                                                             # the hook is there on frame 0
    line(im, "Tonight, the closest", 316, 88, a, GL, blur=26); line(im, "supermoon", 446, 178, a, GL, HONEY, blur=30); line(im, "since January 2018", 582, 92, a, GL, blur=26)
    a = win(t, l2 - .15, M.DOWN, .4); line(im, "Best view", 312, 84, a, GL, blur=26); line(im, "an hour", 436, 172, a, GL, HONEY, blur=30); line(im, "after sunset", 578, 128, a, GL, HONEY, blur=28)
    b = min(a, ez((t - l2 - 3.1) / .4)); line(im, "Look east-northeast,", 1424, 58, b, blur=18, dark=230); line(im, "low in the sky", 1494, 58, b, blur=18, dark=230)
    a = win(t, M.DOWN + .3, l4 - .1); h = M.hours(t, 1); m = 5 * int(h * 12 + .5); d = 23 + m // 1440; m %= 1440
    line(im, "Best time to look", 318, 104, a, GL, HONEY, blur=26); line(im, "About an hour after sunset, India time", 420, 44, a, blur=16, dark=220); line(im, f"On the map now: {m // 60:02d}:{m % 60:02d} GMT, {d} December", 480, 32, a * .92, blur=14, dark=220)
    pins(im, t)
    a = win(t, l4 + .3, M.CL + .05); line(im, "Closest to Earth", 326, 124, a, GL, HONEY, blur=30); line(im, "2pm", 462, 120, a, GL, blur=26); line(im, "this afternoon", 574, 84, a, GL, blur=26); line(im, "08:30 GMT, 24 December", 1500, 38, a * .95, blur=14, dark=200)
    a = win(t, M.CL + .1, l5 - .3); line(im, "Best chance tonight", 330, 104, a, GL, HONEY, blur=26); line(im, "ECMWF, GFS and ICON forecasts, by Open-Meteo", 432, 34, a, blur=14, dark=225)
    a = win(t, l5 - .05, l7 + .75); line(im, "Send this to someone", 352, 98, a, GL, blur=26); line(im, "who'd want to see it", 462, 98, a, GL, HONEY, blur=26); return im
def caption(im, t, dark=False):
    for a, b, s in CAPS:
        if a <= t <= b:
            f = font(IB, 46); L = [s]
            if f.getlength(s) > 860: q = s.split(); j = min(range(1, len(q)), key=lambda j: max(f.getlength(" ".join(q[:j])), f.getlength(" ".join(q[j:])))); L = [" ".join(q[:j]), " ".join(q[j:])]
            for k, l in enumerate(L): line(im, l, 1575 - 30 * (len(L) - 1) + 60 * k, 46, win(t, a, b, .12), blur=16, dark=235)
def close(t):
    u = max(t - l7 - .3, 0); im = print_shot(u).astype(np.float32); s = 2.7; a, g = ez((u - s) / .4), ez((t - GET) / .35)
    k = dict(blur=2, dark=0); line(im, "The moon on the day", 296, 78, a, GL, INK, **k); line(im, "you were born", 388, 78, a, GL, INK, **k); line(im, "Get yours at warmsector.com", 486, 52, g, IB, (150, 84, 40), **k); return im
def frame(t, pl):
    im = overlay(pl, t) if pl is not None and t < l7 + .85 else None
    if t > l7 + .3: u = ez((t - l7 - .3) / .5); e = close(t); im = e if im is None or u >= 1 else im * (1 - u) + e * u
    caption(im, t); return np.clip(im + .5, 0, 255).astype(np.uint8)
def main():
    a = sys.argv[1:]
    if a[0] == "--stills":
        os.makedirs(a[1], exist_ok=True)
        for p in glob.glob(a[2] + "/**/t_*.jpg", recursive=True): t = float(p[-9:-4]); Image.fromarray(frame(t, cv2.resize(np.asarray(Image.open(p)), (W, H), interpolation=cv2.INTER_CUBIC))).resize((540, 960)).save(f"{a[1]}/t_{t:05.2f}.jpg", quality=90)
        for t in (l7 + .95, l7 + 2.4, DUR - .1): Image.fromarray(frame(t, None)).resize((540, 960)).save(f"{a[1]}/t_{t:05.2f}.jpg", quality=90)
    if a[0] == "--part":                                                                      # one of n silent pieces: frames lo..hi, from the plate pieces in a[3]
        i, n = int(a[1]), int(a[2]); NF = int(round(DUR * FPS)); lo, hi = NF * i // n, NF * (i + 1) // n; os.makedirs(a[4], exist_ok=True); P = sorted(glob.glob(a[3] + "/**/p*.mp4", recursive=True), key=os.path.basename); assert len(P) == 20, len(P); r = None
        if lo < M.N:
            l = os.path.join(a[4], "list.txt"); open(l, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in P)); r = subprocess.Popen([FF, "-v", "error", "-f", "concat", "-safe", "0", "-i", l, "-vf", f"trim=start_frame={lo},setpts=PTS-STARTPTS,scale=in_color_matrix=bt709:in_range=tv:out_range=pc", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-video_track_timescale", "15360", os.path.join(a[4], f"c{i:02d}.mp4")], stdin=subprocess.PIPE)
        for f in range(lo, hi): pl = np.frombuffer(r.stdout.read(W * H * 3), np.uint8).reshape(H, W, 3) if f < M.N else None; p.stdin.write(frame(f / FPS, pl).tobytes()); (f - lo) % 15 == 0 and print(f, hi, flush=True)
        p.stdin.close(); assert p.wait() == 0
        if r: r.kill()
        if os.path.exists(os.path.join(a[4], "list.txt")): os.remove(os.path.join(a[4], "list.txt"))
    if a[0] == "--cover":
        im = cv2.resize(np.asarray(Image.open(a[1]).convert("RGB")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32); outline(im, 1.6); line(im, "Look east", 350, 190, 1, GL, HONEY, blur=30); line(im, "tonight", 545, 190, 1, GL, HONEY, blur=30); line(im, "The closest supermoon since 2018", 1560, 52, 1, dark=230); line(im, "warmsector.com", 1640, 38, 1); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(HERE, "cover.jpg"), quality=94)
    if a[0] == "--check":                                                                     # overlapping labels, and how long each stays up
        bad, up = set(), {}
        for t in np.arange(M.DOWN, l4 + .5, .1):
            pins(np.zeros((H, W, 3), np.float32), t); L = [b for b in BOXES if b[5] > .01]
            for b in L:
                if b[5] > .6: up[b[0]] = up.get(b[0], 0) + .1
                if b[2] < 520 or b[4] > 1500: bad.add(("edge", b[0], round(t, 1), int(b[2]), int(b[4])))
            for i, p in enumerate(L):
                for q in L[i + 1:]:
                    if p[1] < q[3] + 6 and q[1] < p[3] + 6 and p[2] < q[4] and q[2] < p[4]: bad.add((p[0], q[0], round(t, 1)))
                for q in L:
                    if q is not p and p[1] - 6 < q[6] < p[3] + 6 and p[2] < q[7] < p[4]: bad.add(("dot of " + q[0], p[0], round(t, 1)))
        print("seconds up", {k: round(v, 1) for k, v in up.items()}); g = {}
        for b in sorted(bad, key=str): g.setdefault(b[:2], []).append(b[2])
        print("clashes", {k: (min(v), max(v)) for k, v in g.items()}); print("passes", {p[0]: round(p[5], 1) for p in PINS}); print("captions", CAPS)
if __name__ == "__main__": main()
