"""The photographs, brought to life. Times Square: the real ball drops, 2027 lights, confetti. Guam, the Diomedes, Pago Pago: real places in their own light. Each takes film seconds, gives float32 RGB."""
import math, os, cv2, numpy as np
from functools import lru_cache
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); f = np.float32; W, H = 1080, 1920
def ss(t, p, q): u = min(max((t - p) / max(q - p, 1e-6), 0), 1); return u * u * (3 - 2 * u)
@lru_cache(None)
def img(n): return cv2.cvtColor(cv2.imread(f"{D}/{n}"), cv2.COLOR_BGR2RGB).astype(f)
@lru_cache(None)
def grid(): return np.mgrid[:H, :W].astype(f)
BM = {"2": "0111111110 1111111111 1111111111 1110000111 0000000111 0000011110 0001111100 0111110000 1111000000 1111111111 1111111111 1111111111", "0": "0111111110 1111111111 1111111111 1110000111 1110000111 1110000111 1110000111 1110000111 1110000111 1111111111 1111111111 0111111110", "7": "1111111111 1111111111 1111111111 0000001111 0000011110 0000011100 0000111100 0000111000 0001111000 0001110000 0001110000 0001110000"}
@lru_cache(None)
def ts():
    z = np.load(f"{D}/ts.npz"); Q = z["sign"].astype(f); hm = cv2.getPerspectiveTransform(f([(0, 0), (51, 0), (51, 14.6), (0, 14.6)]), Q); P = []
    for k, c in enumerate("2027"):
        for j, r in enumerate(BM[c].split()):
            P += [(2.2 + k * 12.2 + i + .5, 1.3 + j + .5) for i, b in enumerate(r) if b == "1"]
    P = cv2.perspectiveTransform(f([P]), hm)[0]; b = cv2.imread(f"{D}/ts_ball.png", -1).astype(f); return z["ball"], P, b[..., 2::-1], b[..., 3] / 255
R_ = np.random.default_rng(27); SPK = R_.uniform(-1, 1, (420, 2)); SPK = SPK[np.hypot(*SPK.T) < .96]; SPP = R_.random((len(SPK), 3))
CONF = np.random.default_rng(5).random((1500, 9)); CC = f([(255, 214, 130), (255, 244, 226), (246, 178, 104), (255, 226, 170), (236, 150, 160), (255, 206, 118)])
def confetti(im, t, t0, a=1., dens=1.):
    s = t - t0
    if s < 0 or a < .01: return im
    for blur, lo, hi, size in ((0, 0, 1130, 11), (0, 1130, 1400, 20), (9, 1400, 1500, 46)):
        L = np.zeros((H, W, 4), f)
        for c in CONF[lo:int(lo + (hi - lo) * dens)]:
            v = (230 + 260 * c[2]) * (size / 14) ** .7; y = -60 + v * (s - c[1] * 3.2) + 0
            if y < -60: continue
            y = (y + 60) % (H + 900 * c[8] + 120) - 60
            if y > H + 50: continue
            x = c[0] * (W + 160) - 80 + 46 * math.sin(s * (1.1 + c[3]) + 6.3 * c[4]) + 26 * s * (c[5] - .5); th = 6.3 * c[6] + s * (2 + 4 * c[7]); w = size * (.35 + .65 * abs(math.cos(s * (3 + 5 * c[3]) + 6 * c[5]))); h = size * .62; ca, sa = math.cos(th), math.sin(th)
            q = np.round(np.array([(x + ca * u * w - sa * k * h, y + sa * u * w + ca * k * h) for u, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * 16).astype(np.int32); sh = .62 + .5 * abs(math.sin(s * (3 + 5 * c[3]) + 6 * c[5])); cv2.fillConvexPoly(L, q, (*[float(z) for z in np.minimum(CC[int(c[4] * 6) % 6] * sh, 255)], 255.), cv2.LINE_AA, 4)
        if blur: L = cv2.GaussianBlur(L, (0, 0), blur)
        k = L[..., 3:] / 255 * a * (.8 if blur else 1); im = im * (1 - k) + L[..., :3] * a * (.8 if blur else 1) if not blur else im * (1 - k) + L[..., :3] * a * .8
    return im
def pal(u):                                                                                                 # champagne, cream, amber, rose: the film's own golds
    C = f([(255, 206, 126), (255, 240, 214), (255, 168, 120), (255, 224, 164), (232, 150, 170), (255, 206, 126)]); u = (u % 1) * 5; i = np.clip(u.astype(int), 0, 4); k = (u - i)[..., None]; return C[i] * (1 - k) + C[i + 1] * k
def square(t, cam, bally, night=1., lit=0., gold=0., conf=None, dens=1.):
    """cam (x, y, zoom) in plate pixels; bally the ball's height; lit 0..1 the 2027; gold 0..1 the midnight wash"""
    (bx, by0, m, r), P, B, BA = ts(); x, y, z = cam; M = f([[z, 0, W / 2 - x * z], [0, z, H / 2 - y * z]]); inter = cv2.INTER_AREA if z < .7 else cv2.INTER_LINEAR; p = img("ts_plate.jpg"); im = cv2.warpAffine(p, M, (W, H), flags=inter, borderMode=cv2.BORDER_REFLECT); Y, X = grid(); g = im.mean(-1, keepdims=True); sx, sy = bx * z + M[0, 2], bally * z + M[1, 2]; R = r * z
    scr = np.clip(((Y - M[1, 2]) / z - (3052 - (X - M[0, 2]) / z * .0845)) / 6, 0, 1)[..., None]              # the great screen under the sign
    if night > 0:
        d = np.hypot(X - sx, Y - sy); c = pal(f(t * .13)[None])[0]; n = (g * .17 + im * .06) * f([.98, .74, 1.12]) + f([12, 8, 22]); sky = np.clip((im[..., 2:] - 176) / 26, 0, 1) * np.clip((im[..., :1] - 120) / 30, 0, 1); n = n * (1 - sky) + f([22, 14, 40]) * sky
        glow = np.exp(-(d / (R * 1.9)) ** 2)[..., None] * .95 + np.exp(-d / (R * 2.6))[..., None] * .35; n += g / 255 * glow * c * .85; n += g / 255 * f([255, 186, 110]) * gold * .5
        u = ((X - M[0, 2]) / z / 1500 + (Y - M[1, 2]) / z / 900 - t * .22); led = pal(u) * (.13 + .12 * gold) + f([20, 12, 30]); dots = .72 + .28 * np.cos((X - M[0, 2]) / z * .52) * np.cos((Y - M[1, 2]) / z * .52); n = n * (1 - scr) + led * dots[..., None] * scr; im = im * (1 - night) + n * night
    else:
        u = (X - M[0, 2]) / z / 1500 + (Y - M[1, 2]) / z / 900 - t * .22; dots = .82 + .18 * np.cos((X - M[0, 2]) / z * .52) * np.cos((Y - M[1, 2]) / z * .52); im = im * (1 - scr) + (pal(u) * .42 + f([128, 122, 138])) * dots[..., None] * scr
    Z = z; mm = int(m); A = f([[Z, 0, sx - mm * Z], [0, Z, sy - mm * Z]]); b = cv2.warpAffine(B, A, (W, H), flags=inter); ba = cv2.warpAffine(BA, A, (W, H), flags=inter)[..., None]
    if night == 0:
        dx, dy = (X - sx) / max(R, 1), (Y - sy) / max(R, 1); lum = np.clip(b.mean(-1, keepdims=True) / 255 - .25, 0, 1); b = b * 1.12 + pal(np.hypot(dx, dy) * .5 - t * .22) * lum * .62
    if night > 0:
        L = b.mean(-1) / 255; dx, dy = (X - sx) / max(R, 1), (Y - sy) / max(R, 1); q = np.arctan2(dy, dx) / 6.283; rr = np.hypot(dx, dy); c = pal(rr * .55 - t * .30 + .12 * np.sin(q * 6.283 * 5 + t * 1.6)); tw = .92 + .16 * np.sin(12.9 * np.round(dx * 19 + np.round(dy * 21) * .5) + 78.2 * np.round(dy * 21) + t * 7); nb = c * (np.clip(L * 1.55, 0, 1.25) ** 1.05 * tw * 1.25 + .07)[..., None] + 255 * np.clip(L - .62, 0, 1)[..., None] * 1.6; nb = nb * (1 - .35 * gold) + (nb.mean(-1, keepdims=True) * f([1.5, 1.16, .62])) * .35 * gold; b = b * (1 - night) + np.clip(nb, 0, 330) * night
    im = im * (1 - ba) + b * ba; add = np.zeros((H // 2, W // 2, 3), f)
    if True:
        for (u, v), (h1, h2, h3) in zip(SPK, SPP):
            k = max(0, math.sin(t * (1.6 + 3 * h1) + 6.3 * h2)) ** 10
            if v > .55 and abs(u) < .3 or k < .05: continue
            px, py = int((sx + u * R) / 2), int((sy + v * R) / 2); l = int((3 + 9 * h3) * k * max(z, .6)) + 1
            if l < px < W // 2 - l and l < py < H // 2 - l: add[py - l:py + l + 1, px] += 210 * k; add[py, px - l:px + l + 1] += 210 * k; add[py - 1:py + 2, px - 1:px + 2] += 160 * k
        im += cv2.resize(cv2.GaussianBlur(add, (0, 0), .8), (W, H))
    q = P * z + M[:, 2]; br = max(11.5 * 2 * z, 2.); day = 1 - night; Ls = np.zeros((H, W, 3), f); rng = SPP[np.arange(len(q)) % len(SPP)]
    for (px, py), h in zip(q, rng):
        if -20 < px < W + 20 and -20 < py < H + 20: tw = .78 + .22 * math.sin(t * (3 + 5 * h[0]) + 6.3 * h[1]); on = max(lit * tw, day * (.62 + .45 * (h[2] > .86)) * .92, .10); c = f([255, 206, 118]) * on if night > .5 else f([238, 122, 108]) * on; cv2.circle(Ls, (int(px * 16), int(py * 16)), int(br * 16 * .5), tuple(float(v) for v in c), -1, cv2.LINE_AA, 4)
    im = im * (1 - np.clip(Ls.max(-1, keepdims=True) / 40, 0, 1)) + Ls * 1.05
    if night > 0 and lit > .02: im += cv2.resize(cv2.GaussianBlur(cv2.resize(Ls, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 7), (W, H)) * .8 * lit
    if night > 0:
        hot = np.clip(im - 150, 0, None); s = cv2.resize(hot, (W // 4, H // 4), interpolation=cv2.INTER_AREA); im += cv2.resize(cv2.GaussianBlur(s, (0, 0), 3) * .5 + cv2.GaussianBlur(s, (0, 0), 14) * .75 + cv2.GaussianBlur(s, (0, 0), 40) * .5 * (1 + gold), (W, H)) * night
    if conf is not None: im = confetti(im, t, conf, 1., dens)
    return np.clip(im, 0, 255)

import sys; sys.path.append(os.path.abspath(D + "/../../new-year-light")); from PIL import Image; import fire
def push(n, t, z0=1., z1=1.09, T=9., cx=.5, cy=.5):
    """slow push into a plate; returns the picture and a map from plate fractions to screen"""
    p = img(n + ".jpg"); h, w = p.shape[:2]; b = W / w * 1.0; z = b * (z0 + (z1 - z0) * min(max(t / T, 0), 1.3)); x = min(max(cx * w, W / 2 / z), w - W / 2 / z); y = min(max(cy * h, H / 2 / z), h - H / 2 / z); M = f([[z, 0, W / 2 - x * z], [0, z, H / 2 - y * z]]); return cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA if z < .8 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), lambda u, v: (u * w * z + M[0, 2], v * h * z + M[1, 2])
def ripple(im, y0, t, amp=5.):                                                                             # water that moves, below y0
    Y, X = grid(); d = np.clip((Y - y0) / 260, 0, 1); return cv2.remap(im, X + d * amp * np.sin(Y * .16 / (1 + d) + t * 2.1) * np.cos(X * .011 + t * .6), Y + d * amp * .5 * np.sin(X * .02 + Y * .09 - t * 1.7), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def rockets(im, shells, y0=None, k=.5):
    """fireworks over a photograph; below y0 the water carries them, upside down, broken and dim"""
    q = np.asarray(fire.fireworks(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).convert("RGBA"), shells).convert("RGB")).astype(f)
    if y0 is not None:
        g = np.clip(q - im, 0, None); y0 = int(y0); m = H - y0; r = cv2.GaussianBlur(cv2.resize(g[:y0][::-1], (W, int(y0 * .72))), (0, 0), sigmaX=5, sigmaY=16); n = min(m, r.shape[0]); a = np.zeros_like(im); a[y0:y0 + n] = r[:n]; Y, X = grid(); q[y0:] = im[y0:] + a[y0:] * k * (.8 + .3 * np.sin(Y[y0:, :, None] * .31 + 5 * np.sin(X[y0:, :, None] * .037 + Y[y0:, :, None] * .05)))
    e = float(np.clip(q - im, 0, None).mean()); return np.clip(q + im * min(e / 40, .3) * f([1.0, .8, .62]), 0, 255)
