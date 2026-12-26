"""data/hi.npz for the runner: South East Asia at 68 pixels a degree (NASA Blue and Black Marble, AWS terrain, tz zones), with a map of how far each place is from its zone's cities, so light can spread outward from them."""
import os, json, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/data/"; Image.MAX_IMAGE_PIXELS = None; A = lambda *v: np.array(v, np.float32); im = lambda f: np.array(Image.open(D + f).convert("RGB"), np.float32)
d = im("blue.png"); h, w = d.shape[:2]; lum = (d @ A(.299, .587, .114))[..., None]; d = d * .72 + lum * .28; d = np.clip((d / 255) ** .76 * 255 * 1.18, 0, 255) * A(1.02, .99, .95)
n = im("black.png") / 255; k = np.clip(n[..., 0] * .6 + n[..., 1] * .4 - np.maximum(n[..., 2] - .12, 0) * .35, 0, 1); pp = 68 / 51.2; li = np.clip((k - np.maximum(.225, gaussian_filter(k, 10 * pp) + .06)) / .45, 0, 1) ** .7; gl = gaussian_filter(li, 3 * pp + .6)
z = np.load(H + "/data/sea_z6.npz"); e = z["e"].astype(np.float32) / 2; Z, x0, y0 = z["o"]; N = 256 * 2 ** int(Z)
lon = 88 + (np.arange(w) + .5) / w * 58; lat = 30 - (np.arange(h) + .5) / h * 44; mx = (lon + 180) / 360 * N - x0 * 256 - .5; my = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * N - y0 * 256 - .5
E = cv2.remap(e, np.tile(mx.astype(np.float32), (h, 1)), np.tile(my.astype(np.float32)[:, None], (1, w)), cv2.INTER_CUBIC)
land = np.clip(E / 10 + .35, 0, 1); q = cv2.GaussianBlur(np.sqrt(np.maximum(E, 0)), (0, 0), 1.6); gy, gx = np.gradient(q); wide = cv2.GaussianBlur(q, (0, 0), 7); Gy, Gx = np.gradient(wide); sh = np.clip((gx + gy) * .42 + (Gx + Gy) * 1.7, -1, 1)
coast = cv2.morphologyEx((land > .5).astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); coast = cv2.GaussianBlur(coast, (0, 0), 1.0)
zn = np.asarray(Image.open(H + "/data/zones_sea.png")).copy(); i = distance_transform_edt(zn[::4, ::4] == 0, return_distances=False, return_indices=True); grow = zn[::4, ::4][i[0], i[1]]; far = distance_transform_edt(zn[::4, ::4] == 0) / 17.0; grow[far > 1.2] = 0; big = cv2.resize(grow, (w, h), interpolation=cv2.INTER_NEAREST); zn = np.where(zn == 0, big, zn); zn[zn == 255] = 0      # so coasts and small islands belong to a zone
s = 8; zs = cv2.resize(zn, (w // s, h // s), interpolation=cv2.INTER_NEAREST); dist = np.full(zs.shape, 9., np.float32); yy, xx = np.mgrid[0:h // s, 0:w // s]
TOWNS = {1: ((-8.56, 125.57), (-3.7, 128.18), (-2.55, 140.7), (-.87, 131.26), (-8.5, 140.4), (.79, 127.38), (-3.36, 135.5)), 2: ((14.6, 121.0), (10.3, 123.9), (7.07, 125.6), (6.92, 122.08), (17.6, 121.7), (3.14, 101.69), (1.35, 103.82), (5.4, 100.3), (5.33, 103.14), (1.55, 110.35), (5.98, 116.07), (4.9, 114.94), (-5.15, 119.43), (1.49, 124.84), (-8.65, 115.22), (-1.24, 116.85), (-10.17, 123.6), (-3.32, 114.59), (-.9, 119.87), (3.3, 117.63), (-3.97, 122.5)),
         3: ((-6.2, 106.85), (-7.25, 112.75), (-6.97, 110.42), (3.59, 98.67), (-2.98, 104.76), (-.95, 100.35), (.51, 101.45), (5.55, 95.32), (-.03, 109.33), (-2.2, 113.9), (13.75, 100.5), (18.79, 98.98), (7.0, 100.47), (15.0, 102.1), (21.03, 105.85), (10.82, 106.63), (16.05, 108.2), (11.56, 104.92), (17.97, 102.6), (19.89, 102.13)), 4: ((16.84, 96.17), (21.97, 96.08), (19.75, 96.1), (20.15, 92.9), (12.44, 98.6), (25.38, 97.4))}
for c, T in TOWNS.items():
    m = zs == c; q_ = np.min([np.hypot(((xx + .5) / (w / s) * 58 + 88 - lo) * np.cos(np.radians(la)), 30 - (yy + .5) / (h / s) * 44 - la) for la, lo in T], 0); dist = np.where(m, q_, dist); print(c, "farthest", round(float(q_[m].max()), 1))
u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
np.savez(H + "/data/hi.npz", day=u8(d), lights=u8(li * 255), glow=u8(gl * 255 * 1.6), land=u8(land * 255), coast=coast, shade=u8(sh * 127 + 128), zone=zn, dist=dist.astype(np.float32), idn=np.asarray(Image.open(H + "/data/idn.png"))); print(d.shape, land.mean())
