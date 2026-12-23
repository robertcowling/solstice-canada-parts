"""compose.py: words, town labels and the print ending over the globe plates from film.py (Australia). Silent; finish.py adds the sound.
    py oz/compose.py --stills OUT PLATEDIR | --part i n PLATEDIR OUT | --cover PLATE.jpg"""
import queue  # noqa: F401  the built-in one, loaded first: this folder also holds a queue.py (it queues the post), which must never run from here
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
TM = M.TM; l1, l2, l3, l4, l5, l7 = M.l1, M.l2, M.l3, M.l4, M.l5, M.l6; DUR = TM["end"]; KEND = int(round((l7 + .3) * FPS))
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
    T = np.arange(M.DOWN + .3, l4 + .7, 1 / 60); h = np.array([M.hours(t, 1) for t in T]); k = np.argmax(h >= TOWN[n]["h"] - 1e-3); return float(T[k])
#        town            side dx  dy  big   (side: +1 the words sit right of the dot, -1 left, 0 centred under)
SPOT = [("Brisbane", -1, 0, -14, 1), ("Sydney", 1, -84, 112, 1), ("Canberra", -1, 0, -32, 0), ("Darwin", 1, -10, 56, 0), ("Melbourne", -1, -20, 84, 1), ("Hobart", 1, 0, 26, 0), ("Alice Springs", 1, 0, -22, 0), ("Adelaide", -1, 0, 20, 0), ("Perth", 1, 0, 0, 0)]
LAST = l4 + .12; W_ = {n: when(n) for n, *_ in SPOT}; W_["Perth"] = min(W_["Perth"], TM["second"] + .6); END = {}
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
        z1, z2 = (37, 52) if n == "Sydney" else (42, 62) if big else (32, 42); A, B_ = label(n, IB, z1, PEARL, 11, 235), label(pm(v["best"]), IB, z2, HONEY, 12, 235); wd = [L[1].shape[1] - 2 * p for L, p in ((A, 33), (B_, 36))]; tw = max(wd); far = x + dx + sd * (34 + tw); e = float(np.clip(((W - 34 - far) if sd > 0 else (far - 34)) / 8, 0, 1)) * float(np.clip((x - 20) / 30, 0, 1)) * float(np.clip((W - 20 - x) / 30, 0, 1)); w *= e
        if w <= .003: continue
        moonrise(im, x, y, big, t - a, w)
        g = (z1 + z2) * .30
        for L, q, k in ((A, wd[0], -1), (B_, wd[1], 1)): put(im, L, x + dx + sd * (34 + q / 2), y + dy + k * g + (4 if k > 0 else -4), w)
        x0 = x + dx + (34 if sd > 0 else -34 - tw); BOXES.append((n, x0, y + dy - g - z1 * .62, x0 + tw, y + dy + g + z2 * .62, w, x, y))
SHOWN = {"Send this to someone you'd love to see it with."}     # already on screen in the titles, so not repeated small
def caps():
    if not os.path.exists(WORDS): return []
    w, out, cur = words(), [], []
    for i, x in enumerate(w):
        cur.append(x); s = " ".join(q[2] for q in cur); gap = i + 1 < len(w) and w[i + 1][0] - x[1] > .45
        if s[-1] in ".?!" or gap or len(s) > 44 or (s[-1] == "," and len(s) > 20): out.append([cur[0][0] - .05, cur[-1][1] + .35, s]); cur = []
    if cur: out.append([cur[0][0] - .05, cur[-1][1] + .35, " ".join(q[2] for q in cur)])
    for p_, q_ in zip(out, out[1:]): p_[1] = min(p_[1], q_[0] - .01)
    return [c for c in out if c[0] < l7 + 2.4 and c[2] not in SHOWN and not c[0] < l2 + 3.5 and not l4 - .2 < c[0] < TM["clear"] - .2 and not TM["clear"] + 1.2 < c[0] < l5 - .2]                                                   # the last lines are the title on the wall
CAPS = caps(); GET = next((a for a, _, s in reversed(words()) if s == "Get"), l7 + 3) - .05          # the closing words appear as they are spoken
# ---- where the sky looks clearest: soft glows only, no areas with edges (clear.json: latitude, longitude, size in degrees, group)
CLR = json.load(open(os.path.join(HERE, "clear.json"))); AMBER = np.array((255, 200, 104), np.float32)
#         side, dx, dy from the town
NAME = {"Brisbane": (-1, 0, -30, 0), "Perth": (1, 0, 0, 1), "Alice Springs": (1, 0, 0, 2), "Hobart": (1, 0, 0, 3), "Sydney": (-1, 0, -26, 4), "Melbourne": (-1, 0, 36, 5)}
@lru_cache(None)
def glows():
    cam = M.cam(M.CL + 1, 3); y, x = np.mgrid[:H, :W].astype(np.float32); o = [np.zeros((H, W), np.float32) for _ in range(4)]
    for la, lo, r, g in CLR["glow"]: p, q = S.project(cam, S.pt(la, lo))[:2], S.project(cam, S.pt(la + r, lo))[:2]; o[g] = 1 - (1 - o[g]) * (1 - .8 * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * (.86 * math.dist(p, q)) ** 2)))
    return [np.clip(cv2.GaussianBlur(a, (0, 0), 30) * 1.12, 0, 1)[..., None] for a in o], {k: S.project(cam, S.pt(M.TOWN[k]["lat"], M.TOWN[k]["lon"]))[:2] for k in NAME}
def clearmap(im, t):
    a = ez((t - M.CL + .45) / .9) * ez((l5 - .3 - t) / .5)
    if a <= .003: return
    G, xy = glows(); L = [ez((t - q) / 1.1) for q in CLR["at"]]; g = np.max([q * l for q, l in zip(G, L)], 0) * a; br = 1 + .08 * math.sin(t * 2.2); im[:] = im * (1 - .70 * g) + np.array((255, 190, 98), np.float32) * g * .74 * br
    for k, (sd, dx, dy, w) in NAME.items():
        w = a * L[w]
        if w <= .003: continue
        T_ = label(k, IB, 46, PEARL, 11, 235); x, y = xy[k]; put(im, glow(17), x, y, .5 * w); put(im, mini(17), x, y, w)
        if k in ("Sydney", "Melbourne"): G_ = label("look for gaps", IB, 34, HONEY, 11, 235); put(im, G_, x + dx + sd * (32 + (G_[1].shape[1] - 66) / 2), y + dy + 46, w)
        put(im, T_, x + dx + sd * (32 + (T_[1].shape[1] - 66) / 2), y + dy, w)
COAST = json.load(open(os.path.join(HERE, "coast.json")))
@lru_cache(None)
def edges():
    """Coastline pieces only, as points on the globe. No borders are drawn anywhere in this film."""
    C_ = COAST["all"] + COAST["aus"]; A, B_ = np.concatenate([np.array(r_)[:-1] for r_ in C_]), np.concatenate([np.array(r_)[1:] for r_ in C_]); n = sum(len(r_) - 1 for r_ in COAST["all"])
    def xyz(p): lo, la = np.radians(p[:, 0]), np.radians(p[:, 1]); return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return xyz(A), xyz(B_), np.arange(len(A)) >= n
def outline(im, t):
    """The coast, one weight everywhere, over the globe."""
    i, j, u = M.mix(t); A, B_, au = edges()
    for k in (0, 1, 3):
        w = (1 - u) if i == k else u if j == k else 0
        if w <= .003: continue
        c, R_, U, F, f, cy = M.cam(t, k); P = []
        for V in (A, B_): q = V - c; z = q @ F; P.append(np.stack([W / 2 + f * (q @ R_) / z, cy - f * (q @ U) / z], 1))
        ok = ((c - A) * A).sum(1) > .004; S_ = (np.stack(P, 1)[ok] * 16).round().astype(np.int32); own = au[ok]
        for sel, th, al, br, sg in ((~own, 1, .34, .15, 5), (own, 3 if k == 0 else 2, .92 if k == 0 else .80, .85 if k == 0 else .55, 9 if k == 0 else 7)):                      # Australia and Tasmania shine; every other coast stays quiet
            m = np.zeros((H, W), np.uint8); cv2.polylines(m, list(S_[sel]), False, 255, th, cv2.LINE_AA, 4); q = m.astype(np.float32) / 255; v = np.clip(cv2.GaussianBlur(q, (0, 0), sg) * 1.5, 0, .75)[..., None] * w * br; im[:] = im * (1 - v * .4) + np.array((120, 214, 220), np.float32) * v; q = q[..., None] * al * w; im[:] = im * (1 - q) + np.array((228, 252, 250), np.float32) * q
def overlay(im, t):
    im = im.astype(np.float32); yy = np.arange(H, dtype=np.float32)[:, None, None]; sh = .34 * np.clip((yy - 1180) / 480, 0, 1) + .30 * np.clip((620 - yy) / 420, 0, 1); im = im * (1 - sh) + np.array((3, 12, 26), np.float32) * sh; outline(im, t); clearmap(im, t); line(im, "warmsector.com", 214, 32, 1, blur=10, dark=150)
    a = 1 - ez((t - l2 + .55) / .35)                                                             # the hook is there on frame 0
    line(im, "Australia,", 330, 200, a, GL, HONEY, blur=30); line(im, "look up tonight", 486, 118, a, GL, blur=28); line(im, "The closest supermoon since 2018", 592, 44, a, blur=16, dark=200); put(im, label("Rising this Christmas Eve", IB, 46, PEARL, 16, 230), 372, 1622, win(t, TM["hook"] + 2.5, l2 - .2))
    a = win(t, l2 - .15, M.DOWN, .4); line(im, "Best view", 318, 92, a, GL, blur=26); line(im, "an hour after sunset", 432, 96, a, GL, HONEY, blur=28)
    b = min(a, ez((t - l2 - 1.15) / .4)); [put(im, label(q, IB, 54, PEARL, 18, 230), 392, y, b) for q, y in (("Look north-east,", 1600), ("low in the sky", 1668))]      # in the ocean, clear of the outline
    a = win(t, M.DOWN + .3, l4 + .15); h = M.hours(t, 1); m = 5 * int(h * 12 + .5); d = 23 + m // 1440; m %= 1440
    line(im, "Best time to look", 318, 104, a, GL, HONEY, blur=26); line(im, "An hour after sunset, local time", 420, 44, a, blur=16, dark=220); line(im, f"On the map now: {m // 60:02d}:{m % 60:02d} GMT, {d} December", 480, 32, a * .92, blur=14, dark=220)
    pins(im, t)
    a = win(t, l4 + .5, M.CL + .05); line(im, "The next full moon on", 306, 76, a, GL, blur=26); line(im, "Christmas Eve", 406, 124, a, GL, HONEY, blur=30); line(im, "2045", 536, 140, a, GL, blur=28)
    a = win(t, M.CL + .1, l5 - .3); line(im, "Best chance tonight", 330, 98, a, GL, HONEY, blur=26); line(im, "ECMWF, GFS and ICON forecasts, by Open-Meteo", 432, 34, a, blur=14, dark=225)
    a = win(t, l5 - .05, l7 + .75); line(im, "Send this to someone", 352, 98, a, GL, blur=26); line(im, "you'd love to see it with", 462, 88, a, GL, HONEY, blur=26); return im
def caption(im, t, dark=False):
    for a, b, s in CAPS:
        if a <= t <= b:
            f = font(IB, 46); L = [s]
            if f.getlength(s) > 860: q = s.split(); j = min(range(1, len(q)), key=lambda j: max(f.getlength(" ".join(q[:j])), f.getlength(" ".join(q[j:])))); L = [" ".join(q[:j]), " ".join(q[j:])]
            for k, l in enumerate(L): line(im, l, 1575 - 30 * (len(L) - 1) + 60 * k, 46, win(t, a, b, .12), blur=16, dark=235)
def close(t):
    """The room (room.py, on this PC only), with the words on the wall above the frame."""
    import room as R
    u = max(t - l7 - .3, 0); im = R.frame(u, DUR - l7 - .3).astype(np.float32); a, g = ez((u - 4.55) / .5), ez((u - 4.8) / .45); k = dict(blur=20, dark=150)
    for w, y, z, v, f_, c in (("The moon on the day", 322, 72, a, GL, PEARL), ("you were born", 408, 72, a, GL, PEARL), ("Get yours at warmsector.com", 504, 46, g, IB, HONEY)): put(im, label(w, f_, z, c, 20, 150), 500, y, v)      # centred on the frame, clear of the window
    return im
def tail(t, pl):
    """One frame of the ending: the dissolve out of the Moon, then the room."""
    u = ez((t - l7 - .3) / .55); im = close(t); im = im if pl is None or u >= 1 else pl.astype(np.float32) * (1 - u) + im * u; caption(im, t); return np.clip(im + .5, 0, 255).astype(np.uint8)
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
        i, n = int(a[1]), int(a[2]); NF = KEND; lo, hi = NF * i // n, NF * (i + 1) // n; os.makedirs(a[4], exist_ok=True); P = sorted(glob.glob(a[3] + "/**/p*.mp4", recursive=True), key=os.path.basename); assert len(P) == 20, len(P); r = None
        if lo < M.N:
            l = os.path.join(a[4], "list.txt"); open(l, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in P)); r = subprocess.Popen([FF, "-v", "error", "-f", "concat", "-safe", "0", "-i", l, "-vf", f"trim=start_frame={lo},setpts=PTS-STARTPTS,scale=in_color_matrix=bt709:in_range=tv:out_range=pc", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-video_track_timescale", "15360", os.path.join(a[4], f"c{i:02d}.mp4")], stdin=subprocess.PIPE)
        if i == n - 1:                                                                        # a few extra frames, without captions, for the dissolve into the room
            x = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "8", "-pix_fmt", "yuv444p", os.path.join(a[4], "x.mp4")], stdin=subprocess.PIPE); hi += 18
        for f in range(lo, hi): pl = np.frombuffer(r.stdout.read(W * H * 3), np.uint8).reshape(H, W, 3) if f < M.N else None; (p if f < KEND else x).stdin.write((frame(f / FPS, pl) if f < KEND else np.clip(overlay(pl, f / FPS) + .5, 0, 255).astype(np.uint8)).tobytes()); (f - lo) % 15 == 0 and print(f, hi, flush=True)
        p.stdin.close(); assert p.wait() == 0
        if i == n - 1: x.stdin.close(); assert x.wait() == 0
        if r: r.kill()
        if os.path.exists(os.path.join(a[4], "list.txt")): os.remove(os.path.join(a[4], "list.txt"))
    if a[0] == "--cover":
        im = cv2.resize(np.asarray(Image.open(a[1]).convert("RGB")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32); outline(im, 0.); line(im, "Australia,", 330, 200, 1, GL, HONEY, blur=30); line(im, "look up tonight", 486, 118, 1, GL, blur=28); put(im, label("Christmas Eve supermoon", IB, 44, PEARL, 16, 220), 400, 1606, 1); put(im, label("warmsector.com", IB, 34, PEARL, 14, 200), 400, 1668, 1); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(HERE, "cover.jpg"), quality=94)
    if a[0] == "--check":                                                                     # overlapping labels, and how long each stays up
        bad, up = set(), {}
        for t in np.arange(M.DOWN, l4 + .5, .1):
            pins(np.zeros((H, W, 3), np.float32), t); L = [b for b in BOXES if b[5] > .01]
            for b in L:
                if b[5] > .6: up[b[0]] = up.get(b[0], 0) + .1
                if b[2] < 520 or b[4] > 1520: bad.add(("edge", b[0], round(t, 1), int(b[2]), int(b[4])))
            for i, p in enumerate(L):
                for q in L[i + 1:]:
                    if p[1] < q[3] + 6 and q[1] < p[3] + 6 and p[2] < q[4] and q[2] < p[4]: bad.add((p[0], q[0], round(t, 1)))
                for q in L:
                    if q is not p and p[1] - 6 < q[6] < p[3] + 6 and p[2] < q[7] < p[4]: bad.add(("dot of " + q[0], p[0], round(t, 1)))
        print("seconds up", {k: round(v, 1) for k, v in up.items()}); g = {}
        for b in sorted(bad, key=str): g.setdefault(b[:2], []).append(b[2])
        print("clashes", {k: (min(v), max(v)) for k, v in g.items()}); print("passes", {p[0]: round(p[5], 1) for p in PINS}); print("captions", CAPS)
if __name__ == "__main__": main()
