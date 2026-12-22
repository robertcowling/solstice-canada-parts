"""photos.py: real photographs of the lake's lightning, brought to life: the bolt strikes and fades, the water moves, the cloud drifts.
Photographs: Fernando Flores (CC BY-SA 2.0) and Ruzhugo27 (CC BY-SA 3.0), Wikimedia Commons. Storm from above: NASA, ISS073-E-80262 to 80345."""
import os, math
from functools import lru_cache
import cv2, numpy as np
from land import noise, sm
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); W, H = 1080, 1920; f32 = np.float32
#        file, middle of the frame (part of the width), waterline (part of the height, 1 = none), brightness, top of crop, crop height
P = dict(strike=("_del_Catatumbo", .205, .862, 1.0, 0, 1), spider=("o_28034874834_", .475, 1, 1.12, 0, 1), palms=("o_25217861751_", .80, 1, .92, 0, 1), twin=("o_26524741636_", .815, .955, .95, 0, 1), claw=("o_22668686290_", .50, 1, 1.0, 0, 1), branch=("o_25041930161_", .40, 1, 1.0, 0, 1),
         sea=("e_bachaquero_1", .435, .78, 1.05, 0, 1), far=("o_27335885792_", .632, .742, 1.25, 0, 1), crown=("o_25135237855_", .765, .885, 1.12, 0, 1), rain=("o_28035558793_", .575, .682, 1.1, 0, 1), pier=("o_24335489591_", .74, .765, 1.15, 0, 1))
def grade(a):
    """the camera's purple to a natural steel blue; the warm light at the waterline is left alone."""
    L = cv2.cvtColor(a.astype(f32) / 255, cv2.COLOR_RGB2Lab); l, A, B = cv2.split(L); cold = sm(-B, -6, 6); A2 = np.where(A > 0, A * (1 - cold) * .55, A) - cold * np.minimum(np.abs(B), 30) * .20; B2 = B * (1 - .25 * cold); return np.clip(cv2.cvtColor(cv2.merge([l, A2.astype(f32), B2.astype(f32)]), cv2.COLOR_Lab2RGB), 0, 1)
@lru_cache(None)
def pic(k):
    """(lit, dark, waterline): the photograph, and the same sky with the bolt taken out and the light gone."""
    f, cx, wl, br, y0, ch = P[k]; a = cv2.imread(f"{D}/ph/{f}.jpg")[..., ::-1]; h, w = a.shape[:2]; cw = int(h * 9 / 16 * 1.0); x0 = int(np.clip(cx * w - cw / 2, 0, w - cw)); a = a[:, x0:x0 + cw]; a = cv2.resize(a, (1188, 2112), interpolation=cv2.INTER_AREA if h > 2112 else cv2.INTER_CUBIC); a = cv2.bilateralFilter(a, 5, 14, 3); a = grade(a) * br
    g = a.max(-1); op = cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))); op = cv2.GaussianBlur(op, (0, 0), 9); th = np.clip((g - op - .035) / .08, 0, 1); th = cv2.dilate(th, np.ones((9, 9), np.uint8)); th[int(wl * 2112) - 6:] *= .0; th = cv2.GaussianBlur(th, (0, 0), 4)[..., None]
    med = np.dstack([cv2.medianBlur(cv2.resize((np.clip(a[..., i], 0, 1) * 255).astype(np.uint8), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 31) for i in range(3)]).astype(f32) / 255; med = cv2.resize(med, (1188, 2112)); base = a * (1 - th) + med * th; soft = cv2.resize(cv2.GaussianBlur(cv2.resize(base, (297, 528), interpolation=cv2.INTER_AREA), (0, 0), 26), (1188, 2112)); base = base * (.42 + .10 / np.maximum(soft.max(-1, keepdims=True), .20)) * .62; return a.astype(f32), (np.clip(base * np.array((.78, .95, 1.14), f32), 0, 1) ** 1.12).astype(f32), wl
def strike(u, long=1.0):
    """how lit, u seconds after a bolt: a jump, one dip, then a slow fade."""
    if u < 0: return 0.
    return float(min(1, u / .034) * ((1 - .42 * math.exp(-((u - .13) / .045) ** 2)) * (math.exp(-max(u - .30, 0) / (.62 * long)))))
def photo(k, t, dur, hits, z0=1.0, z1=1.08, long=1.0, floor=.09, dx=0., dy=0.):
    """k's picture t seconds into its shot of dur."""
    lit, dark, wl = pic(k); u = t / dur; z = z0 + (z1 - z0) * u; e = max(max([strike(t - h, long) for h in hits] + [0]), 0); e = floor + (1 - floor) * e; y, x = np.mgrid[0:H, 0:W].astype(f32); s = 1 / z; cx, cy = 594 + dx * (u - .5), 1056 + dy * (u - .5); X, Y = cx + (x - W / 2) * s, cy + (y - H / 2) * s
    wy = wl * 2112; w = sm(Y, wy + 2, wy + 60) if wl < 1 else np.zeros_like(Y); far = np.clip((Y - wy) / 300, .04, 1); rip = noise(X * .020 / far ** .6, Y * .085 / far ** .5 - t * 2.4) * w * 7 * far; X2 = X + rip; Y2 = Y + noise(X * .012 + 90, Y * .060 / far ** .5 + t * 2.0) * w * 4 * far; drift = (t - dur / 2) * 5 * (1 - sm(Y, wy - 260, wy - 20)) * (1 if wl < 1 else .8)
    a = cv2.remap(lit, X2.astype(f32), Y2.astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); b = cv2.remap(dark, (X2 - drift).astype(f32), Y2.astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); o = a * e + b * (1 - e); hot = np.maximum(a - .72, 0) * e; o = o + cv2.GaussianBlur(hot, (0, 0), 14) * .7 + cv2.GaussianBlur(hot, (0, 0), 50) * .5
    return np.clip((o + np.random.default_rng(int(t * 30)).normal(0, .008, (H, W, 1))) * 255, 0, 255).astype(np.uint8)
# ---- the storm from above
SEQ = list(range(80262, 80292)) + list(range(80298, 80308)) + [80310, 80314] + list(range(80317, 80323)) + list(range(80281, 80292)) + list(range(80300, 80308))
@lru_cache(12)
def top(n):
    a = cv2.imread(f"{D}/top/{n}.jpg")[..., ::-1].astype(f32) / 255; l = a.mean(-1, keepdims=True); c = l + (a - l) * .22; return np.clip(c * np.array((.93, 1.0, 1.10), f32), 0, None) ** 1.0
@lru_cache(None)
def still(): a = top(80317); l = a.mean(-1, keepdims=True); b = top(80292) * 2.2; m = cv2.GaussianBlur(sm(l[..., 0], .45, .85).astype(f32), (0, 0), 14)[..., None]; return ((a * .30 * (1 - m) + np.minimum(b, .5) * m) * np.array((.75, .95, 1.2), f32)).astype(f32)
def above(t, dur, fps=11.):
    u = t / dur; q = t * fps; i = min(int(q), len(SEQ) - 2); v = sm(q - i, .15, .85); a = top(SEQ[i]) * (1 - v) + top(SEQ[i + 1]) * v; a = np.maximum(a, still()); h, w = a.shape[:2]; z = h / H / (1.06 + .34 * u); x, y = np.meshgrid(np.arange(W, dtype=f32), np.arange(H, dtype=f32)); an = math.radians(-3 + 6 * u); X, Y = (x - W / 2) * z, (y - 1010) * z; o = cv2.remap(a, (w * .5 + X * math.cos(an) - Y * math.sin(an)).astype(f32), (h * .57 + X * math.sin(an) + Y * math.cos(an)).astype(f32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); o = np.maximum(o, 0); hot = np.maximum(o - .75, 0); o = o * 1.15 + cv2.GaussianBlur(hot, (0, 0), 30) * .25; o = o / (1 + .30 * o) * 1.13
    return np.clip(np.clip(o, 0, 1) ** .86 * 255, 0, 255).astype(np.uint8)
