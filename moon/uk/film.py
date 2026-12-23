"""film.py: the UK supermoon film's plates: the globe, the Moon, dusk and moonrise, the clear places and the forecast cloud. No words here.
Four scenes, joined by slow dissolves: no quick camera moves.
    py uk/film.py --stills OUT t t t   half size   |   py uk/film.py --part i n OUT"""
import json, math, os, subprocess, sys
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import moonsky as S, moonball as B  # noqa: E401,E402
FPS = 30; W, H = 1080, 1920; FACT = json.load(open(os.path.join(HERE, "../facts.json"))); TOWN = FACT["uk23"]; HONEY = np.array((255, 196, 104), np.float32)
TM = json.load(open(os.path.join(HERE, "times.json")))          # film seconds of each beat: hook closest rises up when look where eve tell print end
hook, closest, rises, up, when, look, where, eve, tell, prnt = (TM[k] for k in ("hook", "closest", "rises", "up", "when", "look", "where", "eve", "tell", "print")); PLATE = prnt + .7; N = int(round(PLATE * FPS))
CUT = [rises - .25, where - .25, tell - .25]; HALF = .55          # the middle of each dissolve, and half its length
def ez(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)
def ramp(t, a, b): return float(ez((t - a) / (b - a)))
def glide(t, a, b, p, q): u = np.clip((t - a) / (b - a), 0, 1); u = .5 * u + .5 * u * u * (3 - 2 * u); return S.orbit(*[x + (y - x) * u for x, y in zip(p[:5], q[:5])], 36, p[5] + (q[5] - p[5]) * u)
_sun, _moon = S.sun, S.moon
def sky(sun_alt=None, high=True):
    """Fix the light: the Sun at a chosen height over Britain (None: the real one), the Moon well up, so no line is drawn by the engine."""
    if sun_alt is not None:
        e, n, u = S.enu(54.4, -3.); a = math.radians(sun_alt); v = u * math.sin(a) + math.cos(a) * (-n * .8 - e * .6); S.sun = lambda h: v
    else: S.sun = _sun
    if high: e, n, u = S.enu(54.4, -3.); m = u * .80 + e * .55 + n * .24; m /= np.linalg.norm(m); S.moon = lambda h: m
    else: S.moon = _moon
def ground(c, scale):
    """Unit position on the Earth of every pixel, and whether there is any ground there."""
    p, R, U, F, f, cy = c; q = 1 / scale; w, h = int(W * scale), int(H * scale); X, Y = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(h) + .5) * q) / f); nr = np.sqrt(1 + X * X + Y * Y); d = [(F[i] + X * R[i] + Y * U[i]) / nr for i in range(3)]
    b = sum(d[i] * p[i] for i in range(3)); disc = b * b - (float(p @ p) - 1); hit = (disc > 0) & (b < 0); t = -b - np.sqrt(np.maximum(disc, 0)); return [p[i] + t * d[i] for i in range(3)], hit
@lru_cache(None)
def shore(): return [np.array([S.pt(la, lo) for lo, la in r]) for r in json.load(open(os.path.join(HERE, "../data/uk_outline.json")))]
def lift_uk(im, c, scale, k, line=1.):
    """The United Kingdom a little brighter than its neighbours, with a thin soft light along its coast."""
    if k <= .01: return im
    p, R, U, F, f, cy = c; m = np.zeros(im.shape[:2], np.uint8); ln = m.copy(); sh = 4
    for v in shore():
        q = v - p; z = q @ F
        if (z <= .01).any() or ((-q * v).sum(1) <= 0).mean() > .5: continue
        xy = np.stack([W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z], 1) * scale; a = np.round(np.clip(xy, -4000, 6000) * 2 ** sh).astype(np.int32)[None]; cv2.fillPoly(m, a, 255, cv2.LINE_AA, sh); cv2.polylines(ln, a, True, 255, max(1, int(round(2 * scale))), cv2.LINE_AA, sh)
    m, ln = (cv2.GaussianBlur(x, (0, 0), s * scale).astype(np.float32)[..., None] / 255 for x, s in ((m, 1.2), (ln, .9))); g = im.astype(np.float32); glow = cv2.GaussianBlur(m[..., 0], (0, 0), 16 * scale)[..., None] * (1 - m)
    g = g * (1 + .17 * k * m) + np.array((226, 232, 255), np.float32) * (.17 * k * line * ln + .035 * k * glow); return g
def moon_on(im, c, scale, x, y, r, tint, al=1.): return B.draw(im, x * scale, y * scale, r * scale, tint=tint, glow=1., alpha=al, mask=1 - S.mask(c, 1., scale), roll=-24)
def shot(c, h, t, SS, scale, cloud=None): return S.frame(c, h, t, "uk", cloud, SS=SS, scale=scale).astype(np.float32)
def opening(t, SS, scale):
    c = glide(t, 0, CUT[0] + HALF, (54.4, -3., 5, 58, .365, 1130), (54.5, -3., 8, 58.5, .338, 1130)); sky(None, False); u = 1 - (1 - np.clip((t + .3) / (CUT[0] + 1), 0, 1)) ** 1.4
    return moon_on(lift_uk(shot(c, 17.2, t, SS, scale), c, scale, 1.), c, scale, 540, 842 - 66 * u, 292 + 18 * u, .95 * (1 - ez((t - .5) / CUT[0])) ** 1.1)
def rising_cam(t): return glide(t, CUT[0] - HALF, CUT[1] + HALF, (54.4, -3., 9, 55, .355, 1130), (54.0, -3., 21, 58, .325, 1130))
def rising(t, SS, scale):
    """Daylight dims to dusk behind the moonrise as it crosses, then night settles, the lights come on and the Moon climbs in the east."""
    a, b = CUT[0] - HALF, CUT[1] + HALF; c = rising_cam(t); h = float(np.interp(t, [a, rises + .6, up + 1.2, when], [12.75, 13.1, 15.45, 15.7])); n = ramp(t, when - 1.0, when + 1.9)
    sky(-14); night = shot(c, 17., t, SS, scale)
    if n < .999:
        sky(13); day = shot(c, 13., t, SS, scale); P, hit = ground(c, scale); v = _moon(h); ma = np.degrees(np.arcsin(np.clip(sum(P[i] * v[i] for i in range(3)), -1, 1))) - S.RISE; ma = np.where(hit, ma, 6).astype(np.float32)
        gone = ramp(t, rises, when); m = (S.sm(ma, -.2, 4.5) * .72 + .16 * gone)[..., None]; gr = np.hypot(np.gradient(ma, axis=1), np.gradient(ma, axis=0)) + 1e-6; px = np.clip(ma / gr / scale, -3000, 3000) * hit + 3000 * (~hit)
        thr = (np.exp(-(px / 1.8) ** 2) * .42 + np.exp(-(px / 8) ** 2) * .12) * S.sm(gr * 0 + 1, 0, 1); dusk = day * np.array((1.17, 1.13, 1.04), np.float32) * (1 - m) + night * np.array((.86, .90, 1.04), np.float32) * m; dusk = dusk + (np.array((232, 230, 255), np.float32) - dusk) * thr[..., None] * (1 - n); im = dusk * (1 - n) + night * n
    else: im = night
    sky(None, False); im = lift_uk(np.clip(im, 0, 255), c, scale, .55 + .45 * n); u = np.clip((t - rises - .2) / (b - rises), 0, 1); g = ramp(t, when - 1.2, when + 3.2)
    return moon_on(im, c, scale, 850 - 65 * g, 872 - 62 * min(u * 2.2, 1) - 78 * g - 16 * u, 92 + 103 * g, 1. - .42 * u, ramp(t, rises - .3, rises + .5))
@lru_cache(None)
def grid(): j = json.load(open(os.path.join(HERE, "../data/cloud_uk.json"))); return j, {k: np.array(v, np.float32) / 100 for k, v in j.items() if k[:2] in ("23", "24")}
def cloud(t):
    x = ramp(t, eve - .4, eve + 4.2); j, g = grid(); lo, la = np.array(j["lon"]), np.array(j["lat"])
    def at(k, u): u = min(max(u, 0), 3.999); i = int(u); return g[k][i] * (1 - u + i) + g[k][i + 1] * (u - i)
    a = {k: at(f"23_{k}", (t - where) / (eve + 2 - where) * 4) * (1 - x) + at(f"24_{k}", (t - eve) / (tell + 1 - eve) * 4) * x for k in ("low", "mid", "high")}; a = {k: cv2.resize(v.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for k, v in a.items()}
    def f(lon, lat): X, Y = ((lon - lo[0]) / (lo[1] - lo[0]) * 4 + 1.5).astype(np.float32), ((lat - la[0]) / (la[1] - la[0]) * 4 + 1.5).astype(np.float32); e = S.sm(np.minimum(np.minimum(lon - lo[0], lo[-1] - lon), np.minimum(lat - la[0], la[-1] - lat)), -.5, 2.5); return [cv2.remap(a[k], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).clip(0, 1) * e for k in ("low", "mid", "high")]
    return f
def best(c, scale):
    """Where the forecast looks clearest: the south-west, then along the south coast. Cornwall, Devon and Dorset, then Hampshire and Sussex: two soft masks over the land."""
    P, hit = ground(c, scale); lat, lon = np.degrees(np.arcsin(np.clip(P[2], -1, 1))), np.degrees(np.arctan2(P[1], P[0])); sm = S.sm; west = 1 - sm(lon, -2.1, -1.7); top = 50.98 + .24 * (1 - sm(lon, -3.9, -3.4)); sw = west * (1 - sm(lat, top - .08, top + .12)); south = (1 - west) * (1 - sm(lat, 51.0, 51.2)) * (1 - sm(lon, .7, 1.0))
    p, R, U, F, f, cy = c; m = np.zeros(lat.shape, np.uint8)
    for v in shore(): q = v - p; z = q @ F; cv2.fillPoly(m, np.round(np.stack([W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z], 1) * scale * 16).astype(np.int32)[None], 255, cv2.LINE_AA, 4)
    m = m.astype(np.float32) / 255 * hit; return (sw * m).astype(np.float32), (south * m).astype(np.float32)
def places(t, SS, scale):
    """Britain held still: the clear places glow, then Christmas Eve's cloud drifts in and the Moon goes behind it."""
    c = glide(t, CUT[1] - HALF, CUT[2] + HALF, (54.3, -3.1, 4, 50, .362, 1170), (54.3, -3.1, 3, 49, .345, 1170)); sky(None, False); x = ramp(t, eve - .2, eve + 4.2); k = .55 * ramp(t, where - .6, where + 1.) + .40 * x
    clear = shot(c, 18.6, t, SS, scale); im = clear * (1 - k) + shot(c, 18.6, t, SS, scale, cloud(t)) * k; im = np.clip(lift_uk(im, c, scale, 1., 1.25 + .75 * x), 0, 255); g = [ramp(t, where + d, where + d + 1.1) * (1 - ramp(t, eve + .2, eve + 2.2)) for d in (1.8, 3.0)]
    if max(g) > .003:
        q = sum(m * v for m, v in zip(best(c, scale), g))[..., None]; halo = cv2.GaussianBlur(q, (0, 0), 20 * scale)[..., None]; im = im * (1 - .30 * q) + HONEY * (.52 * q + .22 * halo * (1 - q)) * (.94 + .06 * math.sin(t * 2.2))
    im = np.asarray(moon_on(im, c, scale, 720, 735 - 12 * ramp(t, where, eve + 3), 212, .42 - .2 * x), np.float32)
    if x > .003:                                                       # a slow bank of cloud across the sky, thin enough to leave a glow
        w, h = im.shape[1], im.shape[0]; X, Y = np.meshgrid(np.arange(w) / scale, np.arange(h) / scale); T = t - eve; n = S.nz(S.fluff(), X * .26 - T * 9, Y * .8 + 40) * .72 + S.nz(S.fluff(), X * .6 - T * 14, Y * 1.7 + 300) * .28; band = S.sm(Y, 400, 690) * (1 - S.mask(c, 1., scale)); v = (S.sm(n, .80 - .85 * x, 1.30 - .60 * x) * .88 * band * min(1, x * 1.6))[..., None]
        im = im * (1 - v) + (np.array((116, 108, 150), np.float32) * (.62 + .5 * n[..., None]) + .16 * im) * v
    return im
def alone(t, SS, scale):
    c = S.orbit(54.8, -3, 14, 48, .30, 36, 2650); sky(None, False); u = np.clip((t - tell) / (PLATE - tell), 0, 1); return moon_on(shot(c, 20., t, SS, scale), c, scale, 540, 1010 - 14 * u, 372 + 14 * u, .06)
SCENES = [opening, rising, places, alone]
def frame(t, SS=1.25, scale=1.):
    for i, x in enumerate(CUT):
        if abs(t - x) < HALF: u = ramp(t, x - HALF, x + HALF); im = np.asarray(SCENES[i](t, SS, scale), np.float32) * (1 - u) + np.asarray(SCENES[i + 1](t, SS, scale), np.float32) * u; break
    else: im = np.asarray(SCENES[sum(t >= x for x in CUT)](t, SS, scale), np.float32)
    return np.clip(im + .5, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--stills":
        from PIL import Image
        os.makedirs(a[1], exist_ok=True)
        for t in map(float, a[2:]): Image.fromarray(frame(t, 1.25, .5)).save(f"{a[1]}/t_{t:05.2f}.jpg", quality=90); print(t, flush=True)
    if a[0] == "--part":
        import imageio_ffmpeg; from multiprocessing import Pool
        i, n = int(a[1]), int(a[2]); lo, hi = N * i // n, N * (i + 1) // n; os.makedirs(a[3], exist_ok=True)
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", f"{a[3]}/p{i:02d}.mp4"], stdin=subprocess.PIPE)
        with Pool(min(3, os.cpu_count())) as P:
            for k, im in enumerate(P.imap(frame, [f / FPS for f in range(lo, hi)])): p.stdin.write(im.tobytes()); (k % 10 == 0) and print(k, hi - lo, flush=True)
        p.stdin.close(); assert p.wait() == 0
