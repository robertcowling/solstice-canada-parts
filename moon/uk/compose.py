"""compose.py: words, labels and the ending over the plates from film.py.   python compose.py --join DIR   |   --part i n OUT"""
import glob, json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); MOON = os.path.join(HERE, ".."); ROOT = os.path.abspath(os.path.join(HERE, "../../../..")); VO = os.path.join(MOON, "voice/uk"); VO = VO if os.path.isdir(VO) else HERE; FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1080, 1920, 30; FD = os.path.join(MOON, "fonts"); GL, IB = os.path.join(FD, "Gloock-Regular.ttf"), os.path.join(FD, "Inter-Bold.ttf")
PEARL, HONEY, INK = (246, 243, 255), (255, 205, 128), (24, 17, 42); PLATES, OUT, PHONE = (os.path.join(HERE, f) for f in ("plates.mp4", "moon-uk-v6.mp4", "moon-uk-v6-phone.mp4")); X = .5; SILENT = os.path.join(HERE, "silent.mp4")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
sys.path.insert(0, HERE); import film as M  # noqa: E402
S = M.S; TM = M.TM; F = M.FACT; hook, closest, rises, up, when, look, where, eve, tell, prnt = (TM[k] for k in ("hook", "closest", "rises", "up", "when", "look", "where", "eve", "tell", "print")); WALL = prnt + .15; DUR = round(max(TM["end"] + 3., WALL + 5.2), 2); ez = lambda x: float(M.ez(x))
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
assert round(F["wider_than_farthest_pct"]) == 14 and F["farthest_2026"][0].startswith("2026/5/31") and F["uk23"]["Lerwick"]["moonrise"].endswith("13:10") and F["uk23"]["Penzance"]["moonrise"].endswith("15:20") and F["closest_since"][0].startswith("2018/1/")
def two(im, a, s1, s2, y=306, z1=84, z2=100, c1=PEARL, c2=HONEY, gap=100): line(im, s1, y, z1, a, GL, c1, blur=28, dark=190); line(im, s2, y + gap, z2, a, GL, c2, blur=28, dark=190)
def gmt(im, a, y): line(im, "GMT", y, 38, a, dark=200)
def overlay(im, t):
    """Few words at a time: they say what the voice says, so there are no captions."""
    im = im.astype(np.float32); line(im, "warmsector.com", 226, 32, .9, blur=10, dark=150)
    a = 1 - ez((t - closest + .45) / .4); two(im, a, "Don't wait for", "Christmas Eve.", 306, 80, 108, c2=PEARL, gap=98); line(im, "Look up tonight.", 1494, 124, a, GL, HONEY, blur=30, dark=200); line(im, "Wednesday 23 December", 1598, 42, a, dark=210)      # frame 0 carries the whole hook
    a = win(t, closest + .15, rises - .35); two(im, a, "The closest supermoon", "since January 2018", 306, 84, 94, gap=98); b = win(t, closest + 1.0, rises - .35); line(im, "Nearly 14% wider", 1490, 118, b, GL, HONEY, blur=28, dark=200); line(im, "than the full moon on 31 May", 1592, 48, b, dark=215)
    a = win(t, rises + .3, when - .35); line(im, "The Moon rises", 316, 124, a, GL, blur=28, dark=190); line(im, "GMT, today", 416, 42, a, dark=200)
    for la, lo, s1, s2, dx, dy, t0 in ((60.3, -1.3, "Shetland", "just after 1pm", -44, -112, rises + .9), (50.55, -7.6, "Up everywhere", "by half past three", 24, 34, up + .85)):
        a = win(t, t0, when - .35)
        if a > .003: x, y, _ = S.project(M.rising_cam(t), S.pt(la, lo)); g, al, _ = spark(); dy > 0 or put(im, (g, al, 0), x, y, a); line(im, s1, y + dy, 54, a, IB, PEARL, x=x + dx, blur=12, dark=235); line(im, s2, y + dy + 58, 58, a, IB, HONEY, x=x + dx, blur=12, dark=235)
    two(im, win(t, when + .3, where - .6), "Best time to look", "from about 5pm", 300, 100, 120, gap=106); gmt(im, win(t, when + .3, where - .6), 492); line(im, "Look east", 1506, 140, win(t, look - 1.25, where - .6), GL, blur=30, dark=200)
    two(im, win(t, where + .3, eve - .1), "Best places", "tonight", 306, 104, 124, gap=112, c2=PEARL); line(im, "The south-west", 1508, 100, win(t, where + 1.9, eve - .1), GL, HONEY, blur=28, dark=225); line(im, "and along the south coast", 1602, 70, win(t, where + 3.0, eve - .1), GL, HONEY, blur=24, dark=235)
    line(im, "Christmas Eve", 340, 132, win(t, eve + .3, tell - .4), GL, blur=30, dark=200); line(im, "Probably just cloud", 1512, 104, win(t, eve + 2.2, tell - .4), GL, blur=24, dark=245); line(im, "ECMWF forecast, 5pm to 9pm GMT", 1604, 38, win(t, eve + 2.2, tell - .4), dark=215)
    two(im, win(t, tell + .2, WALL + .4), "Tell someone", "to look up tonight", 356, 124, 104, gap=126); return im
# ---- the ending: the print, in a photographed frame
sys.path.insert(0, MOON); import ending as EN  # noqa: E402
@lru_cache(None)
def art3():
    """The print at video size: the whole sheet at 1432 px, with the close-up corner (360 x 640 points round the Moon) at 1080 x 1920."""
    a = cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_small.png")), cv2.COLOR_BGR2RGB); c = cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_close.png")), cv2.COLOR_BGR2RGB); a = cv2.resize(a, (EN.PW * 3, int(round(EN.PH * 3))), interpolation=cv2.INTER_CUBIC); a[:c.shape[0], :c.shape[1]] = c; return a
@lru_cache(None)
def small2(): return cv2.cvtColor(cv2.imread(os.path.join(MOON, "data/ivy_small.png")), cv2.COLOR_BGR2RGB)
def calm(x):
    """An even glide with a soft quarter at each end: half the top speed of the usual ease."""
    x = float(np.clip(x, 0, 1)); r = .25; f = lambda v: v * v / (2 * r * (1 - r)); return f(x) if x < r else 1 - f(1 - x) if x > 1 - r else (x - r / 2) / (1 - r)
def pull(t, dur=7.8, move=4.95, up=92):
    """ending.frame's camera with the calm glide, and the picture set 92 px higher inside the camera, so nothing has to be filled in at the foot."""
    u = calm((t - .05) / move); z0 = 4.8; z = z0 ** (1 - u) * (1 + .02 * min(t / dur, 1)); mx, my = EN.X0 + EN.MOON[0] * EN.PW, EN.Y0 + EN.MOON[1] * EN.PH; k = min((z - 1) / (z0 - 1), 1)
    cx, cy = W / 2 + (mx - W / 2 + 14) * k, H / 2 + (my - H / 2 + 6 + 1.4 * min(t, 2)) * k; mat = lambda s, ox, oy: np.float32([[z / s, 0, W / 2 - (cx - ox) * z], [0, z / s, H / 2 - up - (cy - oy) * z]]); im = cv2.warpAffine(EN.wall(), mat(2, 0, 0), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    A = art3() if z > 1.9 else small2(); q = 2 if z < 1.9 else 1; m = mat(A.shape[1] / EN.PW, EN.X0, EN.Y0) * q; pr, al = (cv2.resize(cv2.warpAffine(a, m, (W * q, H * q), flags=cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA) for a in (A, np.full(A.shape[:2], 255, np.uint8))); al = al[..., None].astype(np.float32) / 255; return im * (1 - al) + pr.astype(np.float32) * al
def ending(t):
    """Close on the Moon on its dotted path, one slow, even move out, then the whole print held for two seconds."""
    im = pull(max(t - WALL, 0)); k = dict(col=(44, 32, 66), dark=0); u = t - WALL; a0 = win(u, .3, 2.8, .35); c0 = win(u, 2.82, 4.65, .35); a, b = ez((u - 4.2) / .5), ez((u - 4.3) / .5)
    for y, q, s in ((1290, 90, "The moon on the day"), (1392, 98, "you were born")): line(im, s, y, q, a0, GL, blur=24, dark=235)
    for y, q, s in ((1290, 84, "Get yours at"), (1392, 104, "warmsector.com")): line(im, s, y, q, c0, GL, blur=24, dark=240)
    line(im, "The moon on the day", 250, 84, a, GL, **k); line(im, "you were born", 344, 92, a, GL, **k); line(im, "Get yours at", 1556, 46, b, **k); line(im, "warmsector.com", 1620, 64, b, **k); return im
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
