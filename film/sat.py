"""sat.py: the afternoon the storms went up, 2 October 2026: real GOES-19 pictures (NOAA), one every ten minutes, in natural colour, carried between frames along the cloud's own motion.
    sat.frame(h, cam) h = hours GMT   |   py sat.py H H ...  -> data/sat_*.jpg"""
import glob, os, sys
from functools import lru_cache
import cv2, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); f32 = np.float32; BOX, Q = (6.2, 13.2, -74.2, -68.8), 240
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
@lru_cache(None)
def times(): return sorted({os.path.basename(p)[:4] for p in glob.glob(f"{D}/abi/*_2.npy")})
@lru_cache(None)
def hours(): return np.array([int(t[:2]) + int(t[2:]) / 60 + .08 for t in times()])
def sunup(h): la, lo = np.radians(9.75), np.radians(-71.5); sl = np.radians(180 - 15 * h - 2.7); sd = np.radians(-3.9); return max(np.sin(la) * np.sin(sd) + np.cos(la) * np.cos(sd) * np.cos(lo - sl), .10)
@lru_cache(12)
def pic(i):
    """natural colour, evened out for the sinking sun; 500 m red band gives the detail"""
    t = times()[i]; b, r, n = [np.load(f"{D}/abi/{t}_{k}.npy").astype(f32) / 40000 for k in (1, 2, 3)]; s = r.shape[::-1]; b, n = [cv2.resize(a, s, interpolation=cv2.INTER_CUBIC) for a in (b, n)]; r1 = cv2.GaussianBlur(r, (0, 0), 1.5); det = np.clip(r / np.maximum(r1, .01), .6, 1.6)
    o = []
    for a, lo, hi in ((r * (1 + 0 * det), .004, 1.), (.45 * r + .10 * n * (1 - sm(r, .2, .5)) + .45 * b * (1 + .6 * (det - 1)), .012, 1.), (b * (1 + .6 * (det - 1)), .020, 1.)): p, w = np.percentile(a[::6, ::6], (.7, 99.3)); o.append((a - p) / (w - p) * (hi - lo) + lo)      # the haze taken off and the cloud kept white as the sun goes down
    return np.maximum(np.dstack(o), 0).astype(f32)
@lru_cache(None)
def flow(i):
    f = [(np.clip(cv2.GaussianBlur(pic(k)[..., 0], (0, 0), 1.2), 0, 1) ** .6 * 255).astype(np.uint8) for k in (i, i + 1)]; f = [cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for a in f]
    o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); o.setFinestScale(1); s = (pic(i).shape[1], pic(i).shape[0]); u = lambda a: cv2.resize(cv2.GaussianBlur(a, (0, 0), 5), s, interpolation=cv2.INTER_LINEAR) * 2; return u(o.calc(f[0], f[1], None)), u(o.calc(f[1], f[0], None))
def scene(h):
    T = hours(); i = int(np.clip(np.searchsorted(T, h, "right") - 1, 0, len(T) - 2)); u = float(np.clip((h - T[i]) / (T[i + 1] - T[i]), 0, 1)); fa, fb = flow(i); y, x = np.mgrid[0:fa.shape[0], 0:fa.shape[1]].astype(f32); w = lambda I, f, s: cv2.remap(I, x - f[..., 0] * s, y - f[..., 1] * s, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    v = u * u * (3 - 2 * u); return w(pic(i), fa, u) * (1 - v) + w(pic(i + 1), fb, 1 - u) * v
def frame(h, la, lo, wide, W=1080, H=1920, tw=0.):
    """la, lo: middle of the picture; wide: degrees across"""
    a = scene(h); q = W / wide; k = q / Q; X = ((np.arange(W) + .5) / q + lo - wide / 2 - BOX[2]) * Q - .5; Y = (BOX[1] - (la + H / q / 2 - (np.arange(H) + .5) / q)) * Q - .5; X, Y = np.meshgrid(X.astype(f32), Y.astype(f32)); o = np.maximum(cv2.remap(a, X, Y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0)
    o = o + (o - cv2.GaussianBlur(o, (0, 0), 1.1 * max(k, 1))) * .6; l = o.mean(-1, keepdims=True); big = cv2.GaussianBlur(l[..., 0], (0, 0), 14)[..., None]; o = o * (1 + .55 * (l - big) / np.maximum(l + .25, .3)); l = o.mean(-1, keepdims=True); cl = sm(l, .22, .5); o = np.maximum(l + (o - l) * (1.15 - .75 * cl), 0)
    e = 1.0 - .30 * tw; o = o * e * (1 + cl * tw * (np.array((1.22, .98, .72), f32) - 1)); x = np.clip(o, 0, 1.4); x = np.where(x < .55, x, .55 + .43 * np.tanh((x - .55) / .55)); return np.clip(np.maximum(x, 0) ** (1 / 1.55) * 255, 0, 255).astype(np.uint8)
def tw(h): return float(sm(h, 20.6, 22.1))
if __name__ == "__main__":
    for a in sys.argv[1:]: cv2.imwrite(f"{D}/sat_{float(a):05.2f}.jpg", frame(float(a), 9.85, -71.45, 3.5, tw=tw(float(a)))[..., ::-1], [1, 92]); print(a, flush=True)
