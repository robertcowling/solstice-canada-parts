"""thunder.py: the storm as seen from the ship: a solid of cloud sculpted from rounded heads, broken up by billows, with lightning's light carried out through it.
    py thunder.py [SCALE]  -> data/ship/cloud.npz: moon, L (one picture for each of eight places inside it), al. Our own model, not a picture of the real storm."""
import math, os, sys, time
import numpy as np, cv2
from scipy.ndimage import map_coordinates, distance_transform_edt, gaussian_filter, zoom
f32 = np.float32; HERE = os.path.dirname(os.path.abspath(__file__)); g = np.random.default_rng(12); Q = float(sys.argv[1]) if len(sys.argv) > 1 else 8.; X0, X1, Y0, Y1, Z0, Z1 = -30, 34, -10, 10, 0, 17.5; T0 = time.time(); say = lambda *a: print(round(time.time() - T0, 1), *a, flush=True)
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def worley(n, cells, seed):
    """rounded heads: 1 at the middle of each, 0 between them; repeats"""
    r = np.random.default_rng(seed); p = np.ones((n + 32,) * 3, bool); k = r.integers(0, n, (cells ** 3, 3))
    for d in np.ndindex(2, 2, 2): q = k + 16 - np.array(d) * n; q = np.concatenate([q, q + n]); q = q[((q >= 0) & (q < n + 32)).all(1)]; p[tuple(q.T)] = 0
    d = distance_transform_edt(p)[16:-16, 16:-16, 16:-16] / (n / cells); return np.clip(1 - d * 1.05, 0, 1).astype(f32)
def tile(a, km, c, off=0): n = a.shape[0]; ix = [(((v + off) / km * n) % n).astype(np.int32) for v in c]; return a[np.ix_(*ix)]
nx, ny, nz = int((X1 - X0) * Q), int((Y1 - Y0) * Q * .6), int((Z1 - Z0) * Q); xs, ys, zs = X0 + (np.arange(nx) + .5) * (X1 - X0) / nx, Y0 + (np.arange(ny) + .5) * (Y1 - Y0) / ny, Z0 + (np.arange(nz) + .5) * (Z1 - Z0) / nz; say(nx, ny, nz)
# the shape: how deep inside the storm each place is, in km, from a few big rounded towers and the anvil
q = 4; cx, cy, cz = xs[::q], ys[::q], zs[::q]; X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij"); S = np.full(X.shape, -9., f32)
def ball(x, y, z, r, sq=1.): global S; S = np.maximum(S, r - np.sqrt((X - x) ** 2 + (Y - y) ** 2 + ((Z - z) / sq) ** 2))
for x, y, top, w in ((-3, 1, 14.6, 3.7), (3.6, 2, 13.6, 3.6), (-9.0, .5, 11.0, 2.9), (9.8, 0, 10.0, 2.8), (-14.5, -.5, 7.4, 2.4), (15.2, .5, 7.0, 2.3), (-19.5, 0, 4.8, 1.8), (20.5, 1, 5.0, 1.8), (.5, -4.5, 8.2, 2.6), (-6.5, -4, 6.4, 2.4), (7, -4.4, 5.8, 2.2), (25, 1, 3.4, 1.3), (-24, 1, 3.2, 1.2)):
    z = 1.4
    while z < top: r = w * (1.10 - .38 * z / top) * g.uniform(.82, 1.1); a = g.uniform(0, 6.28); ball(x + math.cos(a) * w * .22, y + math.sin(a) * w * .22, min(z, top - r * .6), r); b = g.uniform(0, 6.28); ball(x + math.cos(b) * r * .8, y + math.sin(b) * r * .7, z + r * .3, r * .62); z += r * .55
for x in np.arange(-21, 22, 1.7): ball(x, g.normal(0, 1), 1.6 + g.random() * 1.2, g.uniform(1.5, 2.5))
wob = .16 * np.sin(X * .31 + 1) * np.cos(Y * .4) + .10 * np.sin(X * .73 + Y * .5); R = wob + np.hypot((X - 2) / np.where(X > 2, 25, 19), (Y - 1) / 9.5); th = 1.5 * np.clip(1 - R, 0, 1) ** .8 + .12 * np.clip(1.1 - R, 0, 1); mid = 14.5 - 1.5 * np.clip(1 - R, 0, 1) ** 2 + .1 * R + .28 * np.sin(X * .42 + .6) + .16 * np.sin(X * 1.1 + Y); S = np.maximum(S, np.where(R < 1.12, th - np.abs(Z - mid) * np.where(Z > mid, 1.2, .9), -9)); S = np.minimum(S, (Z - 1.15) * 1.6); S = S.astype(f32); say("shape")
S = zoom(S, (nx / S.shape[0], ny / S.shape[1], nz / S.shape[2]), order=1).astype(f32); an = sm(np.broadcast_to(zs, S.shape), 12.2, 13.6).astype(f32)
w1, w2, w3 = worley(96, 5, 1), worley(96, 6, 2), worley(96, 7, 3); c = (xs, ys, zs); n = 1.35 * tile(w1, 9., c) + .75 * tile(w2, 4.6, c, 3.3) + .40 * tile(w3, 2.3, c, 1.7) + .22 * tile(w1, 1.25, c, .7); n = n - n.mean(); cs = (xs * .33, ys * .8, zs * 1.6); n2 = .8 * tile(w2, 5., cs) + .5 * tile(w3, 2.2, cs, 2.); n2 = n2 - n2.mean()
D = sm(S + n * 1.25 * (1 - an) + (n2 * .70 + n * .38) * an - .1, 0, .42).astype(f32) * (1 - .55 * an); del n, n2; say("cloud", float((D > .01).mean()))
SIG = 2.4; h = zoom(D, .5, order=1).astype(f32) if Q > 5 else D; k = np.array(h.shape) / np.array(D.shape); step = np.array([(X1 - X0) / h.shape[0], (Y1 - Y0) / h.shape[1], (Z1 - Z0) / h.shape[2]]); I = np.stack(np.meshgrid(*[np.arange(s, dtype=f32) for s in h.shape], indexing="ij")); solid = h > .004; P = I[:, solid]; P0 = np.array([X0, Y0, Z0]); say("lit places", P.shape[1])
def depth(to, far=None, N=22):
    """how much cloud lies between each lit place and a light (a point, or a direction for the Moon)"""
    if far is None: d = (np.array(to) - P0)[:, None] / step[:, None] - .5 - P; L = np.sqrt((((d * step[:, None])) ** 2).sum(0))
    else: d = (np.array(to) * far / step)[:, None] * np.ones((1, P.shape[1]), f32); L = np.full(P.shape[1], far, f32)
    a = 0
    for i in range(N): u = (i + .5) / N; u = u if far is None else u * u; w = 1 / N if far is None else 2 * ((i + .5) / N) / N; a = a + map_coordinates(h, P + d * f32(u), order=1, mode="constant") * f32(w)
    return a * L * SIG, L
def through(t): return .30 * np.exp(-t) + .24 * np.exp(-t * .30) + .20 * np.exp(-t * .09) + .10 * np.exp(-t * .028)      # light that has bounced many times gets further
def view(phi):
    """what the ship sees: front to back"""
    F = np.zeros(h.shape, f32); F[solid] = phi; F = zoom(F, np.array(D.shape) / np.array(h.shape), order=1) if Q > 5 else F; t = np.cumsum(D, 1) * SIG * (Y1 - Y0) / ny; T = np.exp(-t); E = D * SIG * (Y1 - Y0) / ny; return (F * T * E).sum(1).T[::-1].astype(f32), 1 - T[:, -1].T[::-1]
LAMPS = [(-3, -1.0, 9.0), (3.8, -.6, 7.8), (-9., -1.2, 7.2), (9.8, -1.6, 6.2), (.5, -4.4, 4.6), (6, .5, 13.6), (-15, -1.6, 4.6), (16, -1., 4.4)]; o = []
t, _ = depth((-.62, -.50, .60), 12.); up = np.clip((P[2] * step[2]) / 14, 0, 1); front = h[solid]; moon, al = view(.75 * np.exp(-t * .8) + .30 * np.exp(-t * .22) + .025 + .06 * up); say("moon")
for p in LAMPS:
    f = 0; r = np.random.default_rng(int(p[0] * 7 + 300))
    for j in range(3): s = np.array(p) + r.normal(0, 1, 3) * (2.2, .5, 1.7) * (j > 0); t, L = depth(s); f = f + (1 if j == 0 else .45) * through(t) / (L * L + 1.6) ** .8
    o.append(view(f)[0]); say("lamp", p)
np.savez_compressed(os.path.join(HERE, "../data/ship/cloud.npz"), moon=moon, al=al.astype(f32), L=np.stack(o)); 
v = lambda a, m: (np.clip(1 - np.exp(-a * m), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8); cv2.imwrite(os.path.join(HERE, "../data/q6.jpg"), np.vstack([np.hstack([v(moon, 1.2), v(moon * .25 + o[0] * 1.5 + o[3], 1.)]), np.hstack([v(moon * .2 + o[1] * 1.5, 1.), v(moon * .2 + o[2] + o[5] + o[7], 1.)])]))
