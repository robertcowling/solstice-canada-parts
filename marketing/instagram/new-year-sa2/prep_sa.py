"""data/hi.npz for the runner: South America at 68 pixels a degree (NASA Blue and Black Marble, AWS terrain, tz zones), with a map of how far each place is from its nearest bright town, so light can spread outward from the towns."""
import os, json, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../solstice-sunset-sa/data/"; Image.MAX_IMAGE_PIXELS = None; A = lambda *v: np.array(v, np.float32); im = lambda f: np.array(Image.open(D + f).convert("RGB"), np.float32)
d = im("blue.png"); h, w = d.shape[:2]; lum = (d @ A(.299, .587, .114))[..., None]; d = d * .72 + lum * .28; d = np.clip((d / 255) ** .76 * 255 * 1.18, 0, 255) * A(1.02, .99, .95)
n = im("black.png") / 255; k = np.clip(n[..., 0] * .6 + n[..., 1] * .4 - np.maximum(n[..., 2] - .12, 0) * .35, 0, 1); pp = 68.57 / 51.2; li = np.clip((k - np.maximum(.225, gaussian_filter(k, 10 * pp) + .06)) / .45, 0, 1) ** .7; gl = gaussian_filter(li, 3 * pp + .6)
z = np.load(H + "/data/sa_z6.npz"); e = z["e"].astype(np.float32) / 2; Z, x0, y0 = z["o"]; N = 256 * 2 ** int(Z)
lon = -95 + (np.arange(w) + .5) / w * 70; lat = 15 - (np.arange(h) + .5) / h * 75; mx = (lon + 180) / 360 * N - x0 * 256 - .5; my = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * N - y0 * 256 - .5
E = cv2.remap(e, np.tile(mx.astype(np.float32), (h, 1)), np.tile(my.astype(np.float32)[:, None], (1, w)), cv2.INTER_CUBIC)
land = np.clip(E / 10 + .35, 0, 1); q = cv2.GaussianBlur(np.sqrt(np.maximum(E, 0)), (0, 0), 1.6); gy, gx = np.gradient(q); wide = cv2.GaussianBlur(q, (0, 0), 7); Gy, Gx = np.gradient(wide); sh = np.clip((gx + gy) * .42 + (Gx + Gy) * 1.7, -1, 1)
coast = cv2.morphologyEx((land > .5).astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); coast = cv2.GaussianBlur(coast, (0, 0), 1.0)
zn = np.asarray(Image.open(H + "/data/zones_sa.png")).copy(); i = distance_transform_edt(zn[::4, ::4] == 0, return_distances=False, return_indices=True); grow = zn[::4, ::4][i[0], i[1]]; far = distance_transform_edt(zn[::4, ::4] == 0) / 17.14; grow[far > 1.2] = 0; big = cv2.resize(grow, (w, h), interpolation=cv2.INTER_NEAREST); zn = np.where(zn == 0, big, zn)      # so coasts and small islands belong to a zone
s = 8; L = cv2.resize(gaussian_filter(li, 6), (w // s, h // s), interpolation=cv2.INTER_AREA); zs = cv2.resize(zn, (w // s, h // s), interpolation=cv2.INTER_NEAREST); dist = np.full(zs.shape, 9., np.float32)
for c in range(1, 6):
    m = zs == c; v = L * m; t = np.sort(v[m])[-max(3, int(m.sum() * .004))]; dist = np.where(m, distance_transform_edt(~(v >= max(t, 1e-3))) / (68.57 / s), dist)      # degrees to the zone's brightest towns
    print(c, "towns over", round(float(t), 3), "farthest", round(float(dist[m].max()), 1))
    if c in (1, 5): dist = np.where(m, dist * 0, dist)
u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
np.savez(H + "/data/hi.npz", day=u8(d), lights=u8(li * 255), glow=u8(gl * 255 * 1.6), land=u8(land * 255), coast=coast, shade=u8(sh * 127 + 128), zone=zn, dist=dist.astype(np.float32)); print(d.shape, land.mean())
