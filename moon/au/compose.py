"""compose.py: words, town labels and the print ending over the globe plates from film.py (Australia). Silent; finish.py adds the sound.
    py au/compose.py --stills OUT PLATEDIR | --part i n PLATEDIR OUT | --cover PLATE.jpg"""
import glob, json, math, os, re, subprocess, sys
from functools import lru_cache
import cv2, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.join(HERE, ".."); sys.path[:0] = [HERE, UP]; ROOT = os.path.abspath(os.path.join(HERE, "../../../..")); FF = imageio_ffmpeg.get_ffmpeg_exe(); W, H, FPS = 1080, 1920, 30
GL = os.path.join(ROOT, "brand/fonts/Gloock-Regular.ttf"); IB = os.path.join(ROOT, "studio/jobs/history/fonts/static/Inter-Bold.ttf"); _f = os.path.join(UP, "fonts"); GL, IB = (GL, IB) if os.path.exists(GL) else (os.path.join(_f, "Gloock-Regular.ttf"), os.path.join(_f, "Inter-Bold.ttf")); PEARL, HONEY, INK = (255, 246, 238), (255, 204, 120), (38, 28, 44)
WORDS = os.path.join(HERE, "words.json")
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
def words(): w = json.load(open(WORDS)); return w["words"] if isinstance(w, dict) else w
import film as M, moonsky as S  # noqa: E401,E402
@lru_cache(1)
def _clip(): return cv2.VideoCapture(os.path.join(HERE, "ending.mp4"))
_at = [-1, None]
def print_shot(u):
    """The print ending, from ending.mp4: the clean moving picture that finish.py --ending makes."""
    k = min(int(round(max(u, 0) * FPS)), int(_clip().get(7)) - 1)
    if k < _at[0]: _clip().set(1, 0); _at[0] = -1
    while _at[0] < k: _at[1] = _clip().read()[1]; _at[0] += 1
    return cv2.cvtColor(_at[1], cv2.COLOR_BGR2RGB)
TM = M.TM; l1, l2, l3, l4, l5, l6, l7 = (TM[f"l{i}"] for i in range(1, 8)); DUR = TM["end"]; Y45 = TM.get("y2045", l6 - 1.6)
def ez(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
def win(t, a, b, f=.35): return ez((t - a) / f) * ez((b - t) / f)
@lru_cache(None)
def font(p, s): return ImageFont.truetype(p, s)
@lru_cache(300)
def label(s, path, size, col, blur=16, dark=170):
    f = font(path, size); a, d = f.getmetrics(); p = blur * 3; m = Image.new("L", (int(f.getlength(s)) + 1 + 2 * p, a + d + 2 * p), 0); ImageDraw.Draw(m).text((p, p), s, font=f, fill=255); sh = np.clip(np.asarray(m.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255 * 1.5, 0, 1) * dark / 255; m = np.asarray(m, np.float32) / 255; return np.array(col, np.float32) * m[..., None] + np.array((30, 14, 40), np.float32) * (sh * (1 - m))[..., None], m + sh * (1 - m)
def put(im, L, cx, cy, a):
    if a <= .003: return
    rgb, al = L; h, w = al.shape; x, y = cx - w / 2, cy - h / 2; ix, iy = math.floor(x), math.floor(y); A = np.float32([[1, 0, x - ix], [0, 1, y - iy]]); rgb = cv2.warpAffine(rgb, A, (w + 1, h + 1)); al = cv2.warpAffine(al, A, (w + 1, h + 1)); h, w = al.shape; x0, y0, x1, y1 = max(ix, 0), max(iy, 0), min(ix + w, W), min(iy + h, H)
    if x1 > x0 and y1 > y0: s = np.s_[y0 - iy:y1 - iy, x0 - ix:x1 - ix]; im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - al[s][..., None] * a) + rgb[s] * a
def line(im, s, y, size, a, path=IB, col=PEARL, **k): a > .003 and put(im, label(s, path, size, col, **k), W / 2, y, a)
def clock(s): h, m = s.split()[1].split(":"); h = int(h); return f"{h % 12 or 12}:{m}{'am' if h < 12 else 'pm'}"
TOWN = M.TOWN; OUT_ = TM["Perth"] + .05                      # the south-east's labels go as the camera pulls out west
at = lambda n: next((TM[k] for k in (n,) if k in TM), None)
#        town        side  dy   from                     to        (side: +1 the words sit right of the dot, -1 left)
PINS = [("Brisbane", -1, 0, TM["Brisbane"], TM["Canberra"] + 1.2), ("Sydney", 1, -26, TM["Sydney"], OUT_), ("Canberra", -1, 0, TM["Canberra"], OUT_), ("Melbourne", -1, 58, TM["Melbourne"], OUT_)]
WIDE = TM["Perth"] + .6; PINS += [("Hobart", -1, -44, WIDE + .45, l5 - .95), ("Darwin", -1, -14, WIDE, l5 - .1), ("Alice Springs", -1, 0, WIDE + .15, l5 - .1), ("Adelaide", -1, 34, WIDE + .3, l5 - .1), ("Perth", 1, -34, TM["Perth"] + .9, l5 + .05)]
@lru_cache(None)
def dot(big=0): n = 61; y, x = np.mgrid[:n, :n] - 30.; d = np.hypot(x, y); m = np.clip(8.5 + big - d, 0, 1); g = np.exp(-(d / 13) ** 2) * .55; al = m + g * (1 - m); return (np.array((255, 250, 242), np.float32) * m[..., None] + np.array(HONEY, np.float32) * (g * (1 - m))[..., None]).astype(np.float32), al.astype(np.float32)
NUDGE = {"Melbourne": 62}                                                                       # Melbourne's words sit under its dot, clear of the edge
def pins(im, t):
    cam = None
    for n, sd, dy, a, b in PINS:
        w = win(t, a, b, .3)
        if w <= .003: continue
        cam = cam or M.cam(t); v = TOWN[n]; x, y, ok = S.project(cam, S.pt(v["lat"], v["lon"]))
        if not ok or not -40 < x < W + 40: continue
        edge = lambda tw: float(np.clip(((W - 6 - x - 24 - tw) if sd > 0 else (x + NUDGE.get(n, 0) - 24 - tw - 8)) / 24, 0, 1)); put(im, dot(), x, y, w); nx = NUDGE.get(n, 0); u = (t - a) / .9
        if 0 < u < 1: r = 12 + 46 * ez(u); m = np.zeros((H, W), np.uint8); cv2.circle(m, (int(x * 16), int(y * 16)), int(r * 16), 255, 3, cv2.LINE_AA, 4); q = m.astype(np.float32)[..., None] / 255 * (1 - u) * .9; im[:] = im * (1 - q) + np.array(HONEY, np.float32) * q
        for k, (s, col, z) in enumerate(((f"{n} {clock(v['moonrise'])}", PEARL, 40), (f"({v['moonrise_gmt'].split()[1]} GMT)", HONEY, 32))): L = label(s, IB, z, col, 11, 225); tw = L[1].shape[1] - 66; put(im, L, x + nx + sd * (24 + tw / 2), y + dy + (-20 if k == 0 else 24), w * edge(tw if k == 0 else tw + 60))
CAPS = []; _w = words(); _i = 0
for n, c in ((3, "Tonight, Christmas Eve,"), (8, "the closest full moon in nearly nine years"), (3, "rises over Australia."), (2, "Look north-east,"), (6, "about half an hour after sunset."), (4, "Brisbane sees it first,"), (4, "at ten past seven."), (5, "Sydney, twenty-three minutes to nine."), (4, "Canberra, ten to nine."), (5, "Melbourne, sixteen minutes past nine."), (3, "And Perth, last,"), (3, "just before eight."), (6, "That's almost three hours after Brisbane."),
             (8, "And the next full moon on Christmas Eve?"), (2, "2045."), (9, "Send this to someone who'd want to see it."), (9, "And the moon on the day you were born?"), (4, "It's on the print."), (3, "From Warm Sector.")):
    assert norm(_w[_i][2])[:4] == norm(c.split()[0])[:4] or c == "2045.", (_w[_i], c); CAPS.append([_w[_i][0] - .05, _w[_i + n - 1][1] + .35, c]); _i += n
assert _i == len(_w), (_i, len(_w))
for p_, q_ in zip(CAPS, CAPS[1:]): p_[1] = min(p_[1], q_[0] - .01)
CAPS = CAPS[:-2]                                                                                 # the last two are the title on the wall
def overlay(im, t):
    im = im.astype(np.float32); yy = np.arange(H, dtype=np.float32)[:, None, None]; sh = .34 * np.clip((yy - 1330) / 240, 0, 1) + .30 * np.clip((620 - yy) / 420, 0, 1); im = im * (1 - sh) + np.array((22, 9, 34), np.float32) * sh; line(im, "warmsector.com", 214, 32, 1, blur=10, dark=150)
    a = 1 - ez((t - l2 + .55) / .35)                                                             # the hook is there on frame 0
    line(im, "Tonight, the closest", 316, 88, a, GL, blur=26); line(im, "full moon", 446, 178, a, GL, HONEY, blur=30); line(im, "since January 2018", 582, 92, a, GL, blur=26)
    a = win(t, l2 - .05, l3 - 1.05); line(im, "Look north-east", 352, 128, a, GL, HONEY, blur=28); line(im, "about half an hour after sunset", 470, 50, a, blur=16, dark=215)
    a = win(t, l3 - .35, l4 - .1); line(im, "Moonrise, Christmas Eve", 326, 84, a, GL, blur=26); line(im, "Local time, with GMT in brackets", 418, 40, a, blur=14, dark=220)
    a = win(t, l4 + .05, l5 - .05); line(im, "2h 48m later", 340, 136, a, GL, HONEY, blur=28); line(im, "Perth, after Brisbane", 452, 46, a, blur=16, dark=220)
    a = win(t, l5 + 1.4, l6 + .3); line(im, "The next full moon", 334, 76, a, GL, blur=24); line(im, "on Christmas Eve", 424, 76, a, GL, blur=24); line(im, "2045", 578, 214, win(t, Y45 - .1, l6 + .3), GL, HONEY, blur=32)
    a = win(t, l6 + .3, l7 + .75); line(im, "Send this to someone", 352, 98, a, GL, blur=26); line(im, "who'd want to see it", 462, 98, a, GL, HONEY, blur=26)
    pins(im, t); return im
def caption(im, t, dark=False):
    for a, b, s in CAPS:
        if a <= t <= b:
            f = font(IB, 46); L = [s]
            if f.getlength(s) > 860: q = s.split(); j = min(range(1, len(q)), key=lambda j: max(f.getlength(" ".join(q[:j])), f.getlength(" ".join(q[j:])))); L = [" ".join(q[:j]), " ".join(q[j:])]
            for k, l in enumerate(L): line(im, l, 1575 - 30 * (len(L) - 1) + 60 * k, 46, win(t, a, b, .12), blur=16, dark=235)
def close(t):
    u = max(t - l7 - .3, 0); im = print_shot(u).astype(np.float32); s = 3.1; a = ez((u - s) / .4)
    k = dict(blur=2, dark=0); line(im, "The moon on the day", 296, 78, a, GL, INK, **k); line(im, "you were born", 388, 78, a, GL, INK, **k); line(im, "warmsector.com", 482, 42, a, IB, (150, 84, 40), **k); return im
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
        im = cv2.resize(np.asarray(Image.open(a[1]).convert("RGB")), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32); line(im, "Tonight, the closest", 372, 92, 1, GL, blur=26); line(im, "full moon", 512, 190, 1, GL, HONEY, blur=30); line(im, "since 2018", 670, 150, 1, GL, blur=28); line(im, "warmsector.com", 1520, 38, 1); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(HERE, "cover.jpg"), quality=94)
if __name__ == "__main__": main()
