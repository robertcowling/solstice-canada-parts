"""globe.py: the dusk globe (from latitude-56-ring) with the whole world at 30 pixels a degree and tonight's real 250 mb wind and storm risk on it. earth(t, cam, hour, jet, storm) -> float RGB"""
import math, os
from functools import lru_cache
import cv2, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 1080, 1920; f = np.float32
A = lambda *v: np.array(v, f)
def S(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def sea_colour(c):
    x = [-2, 2, 5, 8, 10.5, 14, 18, 25, 30]; p = [(14, 17, 44), (16, 24, 60), (20, 33, 76), (24, 42, 88), (27, 50, 97), (30, 58, 106), (33, 68, 114), (36, 80, 122), (40, 88, 128)]; return np.stack([np.interp(c, x, [q[i] for q in p]) for i in range(3)], -1).astype(f)
@lru_cache(None)
def data():
    d = {}
    for n in ("ring", "uk", "sea"):
        z = np.load(f"{HERE}/data/{n}.npz"); d.update({f"{n}_{k}": z[k] for k in z.files})
    for k in ("day", "land", "sh", "lit", "coast"): Image.MAX_IMAGE_PIXELS = None; d["world_" + k] = np.asarray(Image.open(f"{HERE}/data/world_{k}.jpg"))
    d["X0"], d["X1"], d["Y0"], d["Y1"], d["Q"] = d["ring_box"].astype(float); e = d["uk_uk"].astype(f) / 255; d["uk_edge"] = np.clip((cv2.GaussianBlur(e, (0, 0), 2.4) - .5) * -4 + 1, 0, 1) * e; d["sea_rgb"] = sea_colour(d["sea_sst"]); return d
@lru_cache(None)
def met():
    z = np.load(f"{HERE}/data/jet.npz"); o = {k: np.stack([cv2.GaussianBlur(np.concatenate([a, a[:, :1]], 1).astype(f), (0, 0), {"cape": 2.2, "rain": 2.2}.get(k, .8)) for a in z[k]]) for k in ("u", "v", "cape", "rain")}; return z["hours"].astype(float), o
@lru_cache(8)
def field(k, hour):
    h, o = met(); i = float(np.interp(hour, h, np.arange(len(h)))); a = min(int(i), len(h) - 2); q = i - a; return o[k][a] * (1 - q) + o[k][a + 1] * q
def at(k, hour, la, lo): return cv2.remap(field(k, round(hour, 2)), ((np.asarray(lo) % 360) * 2).astype(f), ((90 - np.asarray(la)) * 2).astype(f), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f)
@lru_cache(None)
def noises():
    r = np.random.default_rng(51)
    def n(s, lo=4.): q = r.standard_normal((1024, 1024)).astype(f); pad = lambda a, k: cv2.GaussianBlur(np.pad(a, 128, mode="wrap"), (0, 0), k)[128:-128, 128:-128]; a = pad(q, s) - .85 * pad(q, s * lo); return a / a.std()
    return n(9), n(3), n(1.1)
@lru_cache(None)
def stars(): r = np.random.default_rng(3); v = r.normal(size=(4200, 3)); return v / np.linalg.norm(v, axis=1)[:, None], r.random(4200) ** 5
def vec(la, lo, up=0.): a, b = np.radians(la), np.radians(lo); return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1) * (1 + up)
class Cam:
    def __init__(s, lat, lon, dist, fov, cy, tilt=0.):
        u = vec(lat, lon); e = np.cross([0, 0, 1.], u); e /= np.linalg.norm(e); n = np.cross(u, e); t = math.radians(tilt)
        s.F = -u * math.cos(t) + n * math.sin(t); s.R = e; s.U = np.cross(s.R, s.F); s.c = u - s.F * dist; s.f = W / 2 / math.tan(math.radians(fov / 2)); s.cy = cy
    def many(s, la, lo, up=0.):
        p = vec(np.asarray(la, float), np.asarray(lo, float), up); q = p - s.c; z = q @ s.F; b = np.sqrt((q * q).sum(-1)); d = q / b[..., None]; m = d @ s.c; di = m * m - (s.c @ s.c - 1); hit = np.where(di > 0, -m - np.sqrt(np.maximum(di, 0)), 1e9); vis = (z > 0) & (hit > b - .012) | ((z > 0) & (di <= 0))
        return W / 2 + s.f * (q @ s.R) / z, s.cy - s.f * (q @ s.U) / z, vis
    def project(s, la, lo, up=0.): x, y, v = s.many([la], [lo], up); return float(x[0]), float(y[0]), bool(v[0])
def ll(p): return np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1))), np.degrees(np.arctan2(p[..., 1], p[..., 0]))
SUN = np.array([.30, .30, .90])
def earth(t, cam, hour, jet=1., storm=1., britain=0., ss=None):
    ss = ss or float(os.environ.get("SS", 1.4)); D = data(); w, h = int(W * ss), int(H * ss); X, Y = np.meshgrid((np.arange(w) + .5 - w / 2) / ss / cam.f, (cam.cy - (np.arange(h) + .5) / ss) / cam.f); d = cam.F + X[..., None] * cam.R + Y[..., None] * cam.U; d /= np.sqrt((d * d).sum(-1))[..., None]; b = d @ cam.c; cc = cam.c @ cam.c; di = b * b - (cc - 1); p = cam.c + (-b - np.sqrt(np.maximum(di, 0)))[..., None] * d; la, lo = ll(p); lu = (lo - cam.lon + 180) % 360 + cam.lon - 180   # longitude running on without a jump at the date line
    per = np.sqrt(np.maximum(cc - b * b, 1e-9)); limb = np.where(b < 0, per - 1, .5).astype(f); yy = np.linspace(0, 1, h, dtype=f)[:, None, None]
    sky = np.zeros((h, w, 3), f) + A(12, 13, 34) * (1 - yy) + A(22, 23, 54) * yy; v, m = stars(); z = v @ cam.F; k = z > .2; x, y = (W / 2 + cam.f * (v[k] @ cam.R) / z[k]) * ss, (cam.cy - cam.f * (v[k] @ cam.U) / z[k]) * ss; ok = (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2); st = np.zeros((h, w), f); st[y[ok].astype(int), x[ok].astype(int)] = m[k][ok] * 800 + 40; sky += cv2.GaussianBlur(st, (0, 0), .75 * ss)[..., None] * A(.95, .92, 1)
    sky += np.exp(-np.maximum(limb, 0) / .011)[..., None] * A(120, 150, 244) * .95 + np.exp(-np.maximum(limb, 0) / .06)[..., None] * A(56, 66, 146) * .85; vis = np.clip(-(d * p).sum(-1), 0, 1).astype(f)
    X0, Y0, Y1, Q = D["X0"], D["Y0"], D["Y1"], D["Q"]; ins = (S(la, Y0 + .3, Y0 + 3) * S(-la, -Y1 + .2, -Y1 + 2)).astype(f); rx, ry = ((lo - X0) % 360 * Q - .5).astype(f), ((Y1 - la) * Q - .5).astype(f); wx, wy = ((lo + 180) * 30 - .5).astype(f), ((90 - la) * 30 - .5).astype(f); any_ = ins.max() > 0
    def mix(k):
        a = cv2.remap(D["world_" + k], wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f)
        if not any_: return a
        q = cv2.remap(D["ring_" + k], rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(f); i = ins[..., None] if q.ndim == 3 else ins; return q * i + a * (1 - i)
    day, lnd, lit, sh, cst = mix("day"), mix("land")[..., None] / 255, mix("lit")[..., None] / 255, mix("sh")[..., None] / 255 - .5, mix("coast")[..., None] / 255
    sx, sy = ((lo - float(D["sea_left"])) % 360 / .5).astype(f), ((float(D["sea_top"]) - la) / .5).astype(f); sq = lambda a: cv2.remap(np.concatenate([a, a[:, :1]], 1), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(f)
    n1, n2, n3 = noises(); T = lambda n, s, a, b_: cv2.remap(n, np.mod(lu * np.cos(np.radians(la)) * s + a, 1023).astype(f), np.mod(la * s + b_, 1023).astype(f), cv2.INTER_LINEAR); fade = float(np.clip(1.5 / (np.linalg.norm(cam.c) - .6), .35, 1)); rp = (T(n1, 26, t * 5, t * 2) * .22 + T(n2, 30, -t * 7, t * 4) * .30 * fade)[..., None]
    sea = sq(D["sea_rgb"]) * (1 + rp * .07); px, py = (X * cam.f / W * 2).astype(f), ((cam.cy - Y * cam.f) / H).astype(f); path = np.exp(-(((px * .8 + .15) / .62) ** 2 + ((py - .60) / .30) ** 2))[..., None]; sea = sea * (1 + path * .20) + path * np.clip(rp * .5 - .12, 0, 1.2) ** 2 * A(180, 196, 226) * .35
    ice = np.clip((sq(D["sea_ice"])[..., None] - .22) / .5 + T(n2, 13, 40, 9)[..., None] * .10, 0, 1) * (1 - lnd); sea = sea * (1 - ice * .86) + (A(128, 138, 192) + T(n1, 11, 5, 80)[..., None] * 3) * ice * .86; sea += cst * A(110, 140, 176) * .42 * (1 - ice)
    lamb = np.clip((p @ (SUN / np.linalg.norm(SUN))) * .30 + .82, .60, 1.08).astype(f)[..., None]; lum = day.mean(-1, keepdims=True) / 255; gnd = day * (.74 + .12 * lum) * (1 + sh * (1.4 + .5 * lum)) * lamb; out = sea * lamb * (1 - lnd) + gnd * lnd
    bl = cv2.GaussianBlur(lit, (0, 0), 3.2 * ss)[..., None]; out += (lit * A(255, 206, 128) * 1.05 + bl * A(190, 112, 52) * .8)
    if britain > 0:
        ux, uy = ((lo + 12) * 96 - .5).astype(f), ((62 - la) * 96 - .5).astype(f); uk = lambda a: cv2.remap(a, ux, uy, cv2.INTER_LINEAR, borderValue=0).astype(f); on = (b < 0) & (lo > -12) & (lo < 4); u = uk(D["uk_uk"]) / 255 * on; e = uk(D["uk_edge"]) * on; g = cv2.GaussianBlur(e, (0, 0), 7 * ss); out = out + (u[..., None] * A(255, 200, 120) * .34 + e[..., None] * A(255, 220, 150) * 1.15 + g[..., None] * A(255, 176, 90) * .9) * britain
    if jet > 0:                                                # how hard the wind blows at jet height, as light
        sp = np.hypot(at("u", hour, la, lo), at("v", hour, la, lo)); k = (S(sp, 62, 150) * .62 * jet)[..., None]; c = np.stack([np.interp(sp, (60, 100, 150), q) for q in ((58, 96, 196), (112, 178, 240), (226, 238, 255))], -1).astype(f); out = out * (1 - k * .62) + c * k * .74
    if storm > 0:                                              # thunderstorm risk: energy and rain together
        s_ = (S(at("cape", hour, la, lo), 1100, 2400) * S(at("rain", hour, la, lo), .12, .7)); fl = .72 + .28 * T(n1, 2.2, 40 * math.floor(t * 7), 17 * math.floor(t * 7)).clip(-1, 3); k = (s_ * storm)[..., None]; out = out * (1 - k * .5) + k * A(236, 84, 148) * .80 * fl[..., None]
    am = (1 - np.exp(-.045 / np.maximum(vis, .04)))[..., None]; out = out * (1 - am * .75) + A(84, 108, 188) * am * .75; aa = np.clip((1 - per) * cam.f * ss / math.sqrt(cc - 1) + .5, 0, 1).astype(f)[..., None] * (b < 0)[..., None]; out = out * aa + sky * (1 - aa)
    out = out + cv2.GaussianBlur(np.clip(out - 190, 0, None), (0, 0), 8 * ss) * .5; im = cv2.resize(out.astype(f), (W, H), interpolation=cv2.INTER_AREA); return 255 * (1 - np.exp(-np.clip(im, 0, None) / 255 * 1.35)) / (1 - math.exp(-1.35)) * .98
@lru_cache(None)
def seeds(): r = np.random.default_rng(9); n = 5200; return np.degrees(np.arcsin(r.uniform(-.93, .97, n))), r.uniform(-180, 180, n), r.random(n), r.random(n)
def streaks(t, cam, hour, lo_mph=58):
    """Wind lines that follow the real flow: each is traced through the field, with a pulse running along it downwind."""
    la, lo, ph, wd = seeds(); x, y, v = cam.many(la, lo, .012); k = v & (x > -260) & (x < W + 260) & (y > -260) & (y < H + 260); k[k] = np.hypot(at("u", hour, la[k][None], lo[k][None]), at("v", hour, la[k][None], lo[k][None]))[0] > lo_mph; la, lo, ph, wd = la[k].copy(), lo[k].copy(), ph[k], wd[k]
    if not len(la): return []
    n, step = 26, .0055; P = []
    for _ in range(n):
        u, v = at("u", hour, la[None], lo[None])[0], at("v", hour, la[None], lo[None])[0]; P.append((la.copy(), lo.copy(), np.hypot(u, v))); la = np.clip(la + v * step, -88, 88); lo = lo + u * step / np.cos(np.radians(la))
    LA, LO, SP = (np.stack([q[i] for q in P]) for i in range(3)); X, Y, V = cam.many(LA, LO, .012); q = np.linspace(0, 1, n)[:, None]; hd = (ph + t * .62 * (.8 + .4 * wd)) % 1 * 1.5; al = np.clip(1 - np.abs(q - hd + .22) / .22, 0, 1) ** 1.2 * np.sin(np.pi * q) ** .5 * V * S(SP, lo_mph, 125)
    return [(np.stack([X[:, i], Y[:, i]], 1), al[:, i], 1.6 + 2.2 * wd[i], (206, 228, 255)) for i in range(X.shape[1]) if al[:, i].max() > .03]
