"""compose.py: words, labels and the ending over the plates from film.py.   python compose.py --join DIR   |   --part i n OUT"""
import glob, json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); MOON = os.path.join(HERE, ".."); ROOT = os.path.abspath(os.path.join(HERE, "../../../..")); VO = os.path.join(MOON, "voice/uk"); VO = VO if os.path.isdir(VO) else HERE; FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30; FD = os.path.join(MOON, "fonts"); GL, IB = os.path.join(FD, "Gloock-Regular.ttf"), os.path.join(FD, "Inter-Bold.ttf")
PEARL, HONEY, INK = (246, 243, 255), (255, 205, 128), (24, 17, 42); PLATES, OUT, PHONE = (os.path.join(HERE, f) for f in ("plates.mp4", "moon-uk-draft.mp4", "moon-uk-phone.mp4")); X = .5; SILENT = os.path.join(HERE, "silent.mp4")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
GAP = 1.9                                                                             # a breath added before the print line, for the unspoken "Tell someone"
sys.path.insert(0, HERE); import film as M  # noqa: E402
S = M.S; TM = M.TM; F = M.FACT; l1, l2, l3, l4, l5, l6, l7, l8, l9 = (TM[f"l{i}"] for i in range(1, 10)); WALL = l9 + .15; DUR = round(max(TM["end"] + 2.2, WALL + 5.2), 2); ez = lambda x: float(M.ez(x))
def ck(hm): h, m = map(int, hm.split()[-1].split(":")); return f"{(h % 12) or 12}:{m:02d}{'am' if h < 12 else 'pm'}"
# ---- type
@lru_cache(None)
def font(p, s): return ImageFont.truetype(p, s)
@lru_cache(300)
def label(s, path, size, col, blur=16, dark=170, tab=False):
    f = font(path, size); d0 = max(f.getlength(c) for c in "0123456789"); r = [(c, d0 if c.isdigit() else f.getlength(c)) for c in s] if tab else [(s, f.getlength(s))]; w = int(sum(x for _, x in r)) + 1; a, d = f.getmetrics(); p = blur * 3; m = Image.new("L", (w + 2 * p, a + d + 2 * p), 0); dr = ImageDraw.Draw(m); x = p
    for c, cw in r: dr.text((x + (cw - f.getlength(c)) / 2 if tab else x, p), c, font=f, fill=255); x += cw
    sh = np.clip(np.asarray(m.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255 * 1.5, 0, 1) * dark / 255; m = np.asarray(m, np.float32) / 255; return np.array(col, np.float32) * m[..., None] + np.array(INK, np.float32) * (sh * (1 - m))[..., None], m + sh * (1 - m), w
def put(im, L, cx, cy, a):
    rgb, al, _ = L; h, w = al.shape; x, y = cx - w / 2, cy - h / 2; ix, iy = math.floor(x), math.floor(y); A = np.float32([[1, 0, x - ix], [0, 1, y - iy]]); rgb, al = cv2.warpAffine(rgb, A, (w + 1, h + 1)), cv2.warpAffine(al, A, (w + 1, h + 1)); h, w = al.shape; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 > x0 and y1 > y0 and a > .003: s = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - al[s][..., None] * a) + rgb[s] * a
def win(t, a, b, f=.35): return ez((t - a) / f) * ez((b - t) / f)
def line(im, s, y, size, a, path=IB, col=PEARL, x=W / 2, **k):
    if a > .003: put(im, label(s, path, size, col, **k), x, y, a)
@lru_cache(None)
def spark():
    r = 34; y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32); q = np.hypot(x, y); core = np.clip(8.5 - q, 0, 1); g = np.exp(-(q / 13) ** 2) * .75; al = core + g * (1 - core); return np.array(PEARL, np.float32) * core[..., None] + np.array(HONEY, np.float32) * (g * (1 - core))[..., None], al, 0
# ---- the towns, lit as the line reaches them.   side: 1 label to the right, -1 to the left; dy nudges
SPOTS = {"Lerwick": ("Shetland", 1, 0, 1), "Inverness": ("Inverness", -1, -14, 0), "Aberdeen": ("Aberdeen", 1, -28, 0), "Edinburgh": ("Edinburgh", 1, -10, 1), "Glasgow": ("Glasgow", -1, 6, 0), "Newcastle": ("Newcastle", 1, 36, 0), "Belfast": ("Belfast", -1, 0, 0), "Manchester": ("Manchester", -1, 0, 0), "Norwich": ("Norwich", -1, 0, 0), "Cardiff": ("Cardiff", -1, -4, 0), "London": ("London", 1, 0, 1), "Penzance": ("Penzance", -1, -10, 1)}
@lru_cache(None)
def lit(): T = np.arange(M.DOWN + .1, l5 + 1, 1 / 60); h = np.array([M.hours(t) for t in T]); return {k: float(T[np.argmax(h >= M.R0[k])]) for k in SPOTS}
def pins(im, t):
    cam = M.cam(t)
    for k, (nm, side, dy, big) in SPOTS.items():
        v = M.TOWN[k]; x, y, ok = S.project(cam, S.pt(v["lat"], v["lon"])); a = win(t, lit()[k], l5 + .35, .3)
        if not ok or a <= .003 or not (40 < x < W - 30 and 480 < y < 1500): continue
        a *= np.clip((y - 480) / 60, 0, 1) * np.clip((1500 - y) / 60, 0, 1); pop = 1 + .8 * math.exp(-max(t - lit()[k], 0) / .25); g, al, _ = spark(); n = int(g.shape[0] * pop); put(im, (cv2.resize(g, (n, n)), cv2.resize(al, (n, n)), 0), x, y, a)
        s1, s2 = (42, 46) if big else (36, 36); A, B_ = label(nm, IB, s1, PEARL, 12, 225), label(ck(v["moonrise"]), IB, s2, HONEY, 12, 225); w = max(A[2], B_[2])
        for L, q in ((A, -.5), (B_, .5)): put(im, L, x + side * (24 + L[2] / 2), y + dy + q * (s1 + 7), a)
def caps():
    p = os.path.join(VO, "words.json")
    if not os.path.exists(p): return []
    w = [[x[0] + GAP * (x[0] >= TM["split"]), x[1] + GAP * (x[0] >= TM["split"]), x[2]] for x in json.load(open(p, encoding="utf-8"))]; out, cur = [], []
    for i, x in enumerate(w):
        cur.append(x); L = len(" ".join(q[2] for q in cur)); stop = x[2].endswith((".", "?", "!")); gap = i + 1 < len(w) and w[i + 1][0] - x[1] > .45
        if stop or gap or L > 47 or " ".join(q[2] for q in cur[-2:]) == "see it" or (x[2].endswith(",") and L > 20): out.append([cur[0][0] - .06, cur[-1][1] + .35, " ".join(q[2] for q in cur)]); cur = []
    if cur: out.append([cur[0][0] - .06, cur[-1][1] + .35, " ".join(q[2] for q in cur)])
    for a, b in zip(out, out[1:]): a[1] = min(a[1], b[0] - .02)
    return out
CAPS = caps()
def caption(im, t):
    for a, b, s in CAPS:
        if a <= t <= b and t < WALL - .1 and a > l2 - .3:
            f = font(IB, 46); L = [s]
            if f.getlength(s) > 830: q = s.split(); j = min(range(1, len(q)), key=lambda j: max(f.getlength(" ".join(q[:j])), f.getlength(" ".join(q[j:])))); L = [" ".join(q[:j]), " ".join(q[j:])]
            for k, x in enumerate(L): line(im, x, 1556 - 30 * (len(L) - 1) + 60 * k, 46, win(t, a, b, .14), blur=16, dark=235)
def hm(a, b): d = round(abs(a - b) * 60); return f"{d // 60}h {d % 60:02d}m"
FULL = 24 + 1 + 28 / 60; BEFORE = hm(FULL, 14 + 48 / 60); AFTER = hm(24 + 16 + 7 / 60, FULL)
assert F["uk23"]["London"]["moonrise"].endswith("14:48") and F["uk24"]["London"]["moonrise"].endswith("16:07") and F["full_gmt"].startswith("2026/12/24 01:28")
def overlay(im, t):
    im = im.astype(np.float32); yy = np.arange(H, dtype=np.float32)[:, None, None]; sh = .34 * np.clip((yy - 1360) / 260, 0, 1); im = im * (1 - sh) + np.array(INK, np.float32) * sh; line(im, "warmsector.com", 226, 32, .9, blur=10, dark=150)
    a = 1 - ez((t - l2 + .45) / .4)                                                    # frame 0 carries the whole hook
    line(im, "Don't wait for", 318, 84, a, GL, blur=26); line(im, "Christmas Eve.", 424, 116, a, GL, blur=26); line(im, "Look up tonight.", 1262, 124, a, GL, HONEY, blur=30, dark=200); line(im, "Wednesday 23 December", 1382, 44, a, dark=210)
    a = win(t, l2 + .15, l3 - .15); line(im, "The closest full moon", 318, 88, a, GL, blur=26); line(im, "since January 2018", 424, 100, a, GL, HONEY, blur=26); b = min(a, ez((t - l2 - .9) / .4)); line(im, f"{F['km_at_full']:,} km away", 1290, 88, b, GL, blur=26); line(im, "Nearly 14% wider than May's full moon", 1392, 42, b, dark=215)
    a = win(t, l3 + .25, M.DOWN + .5); line(im, "Full at 1:28am", 346, 128, a, GL, HONEY, blur=26); line(im, "GMT, Christmas Eve morning", 450, 42, a)
    b = min(a, ez((t - l3 - 1.5) / .4)); line(im, f"London moonrise today: {BEFORE} before", 1392, 44, b, dark=225); b = min(a, ez((t - l3 - 2.4) / .4)); line(im, f"On Christmas Eve: {AFTER} after", 1454, 44, b, dark=225)
    if l4 - .9 < t < l5 + .4:
        a = win(t, l4 + .1, l5 + .2); h = M.hours(t); m = int(h * 60 + .5); line(im, "Moonrise today", 318, 84, a, GL, blur=26); line(im, ck(f"{m // 60}:{m % 60:02d}") + " GMT", 420, 78, a, GL, HONEY, blur=24, tab=True); pins(im, t)
    a = win(t, l5 + .55, l6 - .45); line(im, "Look east", 346, 140, a, GL, HONEY, blur=28); line(im, "once the sky is dark, from about 5pm GMT", 462, 42, a, dark=210)
    a = win(t, l6 + .1, l7 - .15); line(im, "Tonight's cloud", 330, 116, a, GL, blur=28, dark=200); line(im, "ECMWF forecast, 5pm to 9pm GMT", 436, 40, a, dark=225)
    a = win(t, l7 + .15, l8 - .5); line(im, "Christmas Eve", 330, 116, a, GL, HONEY, blur=28, dark=200); line(im, "ECMWF cloud forecast, 5pm to 9pm GMT", 436, 40, a, dark=225)
    a = win(t, l8 + .05, WALL + .4); line(im, "Tell someone", 356, 124, a, GL, blur=26); line(im, "to look up tonight", 482, 104, a, GL, HONEY, blur=26); caption(im, t); return im
# ---- the ending: the print, in a photographed frame
sys.path.insert(0, MOON); import ending as EN  # noqa: E402
@lru_cache(None)
def art3():
    """The print at video size: the whole sheet at 1432 px, with the close-up corner (360 x 640 points round the Moon) at 1080 x 1920."""
    a = cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_small.png")), cv2.COLOR_BGR2RGB); c = cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_close.png")), cv2.COLOR_BGR2RGB); a = cv2.resize(a, (EN.PW * 3, int(round(EN.PH * 3))), interpolation=cv2.INTER_CUBIC); a[:c.shape[0], :c.shape[1]] = c; return a
@lru_cache(None)
def small2(): return cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_small.png")), cv2.COLOR_BGR2RGB)
EN.art, EN.small = art3, small2
def ending(t):
    """Close on the Moon on its dotted path, one slow move out, then the whole print held for about three seconds."""
    im = EN.frame(max(t - WALL, 0), 5.5); im = cv2.warpAffine(im, np.float32([[1, 0, 0], [0, 1, -92]]), (W, H), borderMode=cv2.BORDER_REFLECT).astype(np.float32); k = dict(col=(44, 32, 66), dark=0); u = t - WALL; a0 = win(u, .3, 2.35, .4); a, b = ez((u - 3.15) / .5), ez((u - 3.5) / .5)
    for y, q, s in ((1290, 90, "The moon on the day"), (1392, 98, "you were born")): line(im, s, y, q, a0, GL, blur=24, dark=235)
    line(im, "The moon on the day", 250, 84, a, GL, **k); line(im, "you were born", 344, 92, a, GL, **k); line(im, "Your day, in weather", 1558, 46, b, **k); line(im, "warmsector.com", 1614, 50, b, **k); return im
def frame(t, pl):
    u = ez((t - WALL) / X + .5); im = overlay(pl, t) if pl is not None and u < 1 else None
    if u > 0: e = ending(t); im = e if im is None else im * (1 - u) + e * u
    return np.clip(im + .5, 0, 255).astype(np.uint8)
def grab(t): return np.frombuffer(subprocess.run([FF, "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", PLATES, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout, np.uint8).reshape(H, W, 3)
def tile(L, out, cols):
    w, h = 360, 640; o = Image.new("RGB", (w * cols, h * ((len(L) + cols - 1) // cols)))
    for i, (t, m) in enumerate(L): o.paste(m.resize((w, h), Image.LANCZOS), (w * (i % cols), h * (i // cols)))
    o.save(out, quality=88)
def main():
    a = sys.argv[1]
    if a == "--join":
        P = sorted(glob.glob(os.path.join(sys.argv[2], "**/p*.mp4"), recursive=True), key=os.path.basename); assert len(P) == 20, len(P); l = os.path.join(HERE, "list.txt"); open(l, "w").write("".join(f"file '{os.path.abspath(p)}'\n".replace("\\", "/") for p in P)); subprocess.run([FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", l, "-c", "copy", PLATES], check=True); print(cv2.VideoCapture(PLATES).get(7), M.N)
    if a == "--over":
        L = []
        for p in sorted(glob.glob(os.path.join(sys.argv[2], "**/t_*.jpg"), recursive=True), key=os.path.basename): t = float(os.path.basename(p)[2:7]); L.append((t, Image.fromarray(frame(t, np.asarray(Image.open(p).resize((W, H), Image.BICUBIC))))))
        for t in map(float, sys.argv[3:]): L.append((t, Image.fromarray(frame(t, None))))
        tile(L, os.path.join(HERE, "look.jpg"), 6)
    if a == "--at": tile([(t, Image.fromarray(frame(t, grab(t) if t < M.PLATE - .05 else None))) for t in map(float, sys.argv[2:])], os.path.join(HERE, "look.jpg"), 6)
    if a == "--audio": audio()
    if a == "--part":                                                                  # one of n silent parts (GitHub runners)
        k, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True); nf = int(round(DUR * FPS)); c, d = k * nf // n, (k + 1) * nf // n; r = subprocess.Popen([FF, "-v", "error", "-ss", f"{max(c - .5, 0) / FPS:.4f}", "-i", PLATES, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE) if c < M.N else None
        p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-maxrate", "10M", "-bufsize", "20M", "-pix_fmt", "yuv420p", "-video_track_timescale", "15360", os.path.join(out, f"u{k:02d}.mp4")], stdin=subprocess.PIPE)
        for f in range(c, d): b = r.stdout.read(W * H * 3) if f < M.N else b""; assert f >= M.N or len(b) == W * H * 3, f; p.stdin.write(frame(f / FPS, np.frombuffer(b, np.uint8).reshape(H, W, 3) if b else None).tobytes())
        p.stdin.close(); assert p.wait() == 0; r and r.kill(); print(k, c, d)
    if a == "--join-silent":
        P = sorted(glob.glob(os.path.join(sys.argv[2], "**/u*.mp4"), recursive=True), key=os.path.basename); assert len(P) == 20, len(P); l = os.path.join(HERE, "list.txt"); open(l, "w").write("".join(f"file '{os.path.abspath(p)}'\n".replace("\\", "/") for p in P)); subprocess.run([FF, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", l, "-c", "copy", SILENT], check=True); print(cv2.VideoCapture(SILENT).get(7), int(round(DUR * FPS)))
if __name__ == "__main__": main()
