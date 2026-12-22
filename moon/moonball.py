"""moonball.py: a photoreal full Moon (near side) from NASA's CGI Moon Kit (LRO colour, 4k, svs.gsfc.nasa.gov/4720).

    draw(im, x, y, r, tint=0.0, glow=1.0, horizon=None, squash=1.0, roll=0.0, alpha=1.0, mask=None, expo=1.0, day=0.0) -> im

im      float RGB image, 0..255 (drawn over in display light; returns a new float32 array)
x, y, r centre and radius in pixels        tint     0 pearl .. 1 deep honey (low Moon)
glow    halo strength                      horizon  y pixel of a flat horizon: more red and dim towards it, None for none
squash  height / width (0.93 on the horizon)   roll  degrees clockwise the face is turned (Moon's north is up at 0; as it rises: about -24 in Britain, -121 in central Australia)
mask    (h, w) 0..1, 1 where sky is clear (0 behind the Earth's limb); hides the disc, and dims the halo
day     0 night .. 1 daylight sky: a pale Moon that adds to the sky rather than covering it
"""
import os
from functools import lru_cache
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); f32 = np.float32; N = 1500
def bake():
    """Near side seen square on, as a flat disc: colour only, as a full Moon shows almost no shadows. Writes data/moon_face.png (kept small for the runners)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    c = cv2.cvtColor(cv2.imread(f"{HERE}/data/c4k.tif", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)[:, 1000:3096]; H, W, x0 = 2048, 4096, 1000; c = c.astype(f32) / 65535; n = N; g = ((np.arange(n) + .5) / n * 2 - 1).astype(f32); X, Y = np.meshgrid(g, -g); rr = X * X + Y * Y; Z = np.sqrt(np.clip(1 - rr, 0, 1))
    lat, lon = np.arcsin(np.clip(Y, -1, 1)), np.arctan2(X, np.maximum(Z, 1e-6)); u, v = ((lon / (2 * np.pi) + .5) * W - .5 - x0).astype(f32), ((.5 - lat / np.pi) * H - .5).astype(f32)
    lin = np.clip(cv2.remap(c, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1) ** 2.2
    lum = lin.mean(-1, keepdims=True); m = float(np.median(lum[rr < .9])); lin = np.clip(lum + (lin - lum) * 1.15, 0, None); lin = .30 * (lin / m) ** 1.18                              # maria a little darker, as the eye sees them
    lin = lin * (.84 + .16 * Z ** .5)[..., None]; lin = cv2.GaussianBlur(lin, (0, 0), .7) * -.45 + lin * 1.45
    o = np.clip(lin, 0, 1) ** (1 / 2.2); Image.fromarray((o * 255 + .5).astype(np.uint8)).save(f"{HERE}/data/moon_face.png")
@lru_cache(None)
def face(): return (cv2.cvtColor(cv2.imread(f"{HERE}/data/moon_face.png"), cv2.COLOR_BGR2RGB).astype(f32) / 255) ** 2.2
@lru_cache(8)
def mip(k): return face() if k == 0 else cv2.resize(face(), (N >> k, N >> k), interpolation=cv2.INTER_AREA)
def ss(a, lo, hi): t = np.clip((a - lo) / (hi - lo), 0, 1); return t * t * (3 - 2 * t)
PEARL, HONEY, EMBER = (np.array(c, f32) for c in ((1.0, .985, .95), (1.22, .74, .30), (1.10, .42, .13)))
def draw(im, x, y, r, tint=0.0, glow=1.0, horizon=None, squash=1.0, roll=0.0, alpha=1.0, mask=None, expo=1.0, day=0.0):
    im = np.asarray(im, f32); h, w = im.shape[:2]; bg = np.clip(im / 255, 0, None) ** 2.2; Y, X = np.ogrid[0:h, 0:w]; X = X.astype(f32) - x; Y = Y.astype(f32) - y; q = np.sqrt(X * X + (Y / squash) ** 2) / r
    t = np.full((h, 1), tint, f32) if horizon is None else np.clip(tint + .75 * np.exp(-np.clip(horizon - (Y + y), 0, None) / (r * .75)), 0, 1.6).astype(f32)
    lo = np.clip(t, 0, 1)[..., None]; hi = np.clip(t - 1, 0, 1)[..., None] / .6; col = PEARL * (1 - lo) + HONEY * lo; col = (col * (1 - hi) + EMBER * hi) * (1 - .30 * np.clip(t, 0, 1.6)[..., None] ** 1.5 / 1.6)
    ms = 1 if mask is None else np.asarray(mask, f32)[..., None]
    # halo: a tight bloom, a wide veil, and a faint far one
    if glow > 0:
        d = np.maximum(q - 1, 0); a = .30 * np.exp(-d / .045) + .075 * np.exp(-d / .22) + .016 * np.exp(-d / .9); hc = col * np.array((.92, .96, 1.10), f32) if tint < .3 else col
        bg = bg + (a * glow * alpha * (1 - .7 * day))[..., None] * hc * ms
    x0, x1, y0, y1 = max(int(x - r - 3), 0), min(int(x + r + 4), w), max(int(y - r - 3), 0), min(int(y + r + 4), h)
    if x1 > x0 and y1 > y0:
        k = int(np.clip(np.floor(np.log2(N / 2 / max(r, 1))), 0, 6)); A = mip(k); n = A.shape[0]; c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll)); u, v = np.broadcast_arrays(X[:, x0:x1] / r, Y[y0:y1] / (r * squash))
        U, V = u * c + v * s, -u * s + v * c; e = np.maximum(np.sqrt(U * U + V * V) / .996, 1); m = cv2.remap(A, ((U / e + 1) * n / 2 - .5).astype(f32), ((V / e + 1) * n / 2 - .5).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv = np.clip((1 - q[y0:y1, x0:x1]) * r + .5, 0, 1)[..., None] * alpha; cv = cv * (ms[y0:y1, x0:x1] if mask is not None else 1); m = np.clip(m, 0, None) * col[y0:y1] * expo * 2.3; m = 1.12 * m / (1 + .42 * m); b = bg[y0:y1, x0:x1]; bg[y0:y1, x0:x1] = b * (1 - cv * (1 - day)) + m * cv * (1 - .45 * day)
    return np.clip(bg, 0, 1.0) ** (1 / 2.2) * 255
if __name__ == "__main__":
    import sys
    if "--bake" in sys.argv: bake()
    from PIL import Image
    a = np.full((960, 960, 3), (20, 16, 34), f32); m = np.ones((960, 960), f32); yy, xx = np.mgrid[:960, :960]; m = np.clip(np.hypot(xx - 480, yy - 3300) - 2560, 0, 1).astype(f32)
    b = a.copy(); b[m < .5] = (8, 9, 22)
    Image.fromarray(np.hstack([draw(a, 480, 480, 420), draw(b, 480, 560, 420, .7, horizon=780, squash=.95, mask=m)]).astype(np.uint8)).save(f"{HERE}/data/moon_test.jpg", quality=93)
