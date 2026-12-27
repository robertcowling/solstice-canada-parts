"""data/world7.npz: the solstice films' world textures (NASA Blue Marble and Black Marble), graded the same way, 8192 x 4096. Land from the terrain tiles, so no shapefiles on the runner."""
import os, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../solstice-sunset-sa/data/"; Image.MAX_IMAGE_PIXELS = None
A = lambda *v: np.array(v, np.float32); im = lambda f: np.array(Image.open(D + f).convert("RGB"), np.float32)
d = im("blue_world.png"); raw = d; lum = (d @ A(.299, .587, .114))[..., None]; d = d * .72 + lum * .28; d = np.clip(np.clip((d / 255) ** .76 * 255 * 1.18, 0, 255) * A(1.02, .99, .95), 0, 255).astype(np.uint8)
n = im("black_world.png") / 255; w = np.clip(n[..., 0] * .6 + n[..., 1] * .4 - np.maximum(n[..., 2] - .12, 0) * .35, 0, 1); pp = 8192 / 360 / 51.2; li = np.clip((w - np.maximum(.225, gaussian_filter(w, 10 * pp) + .06)) / .45, 0, 1) ** .7; gl = gaussian_filter(li, 3 * pp + .6)
import film as N
h, ww = li.shape; land = np.zeros((h, ww), np.uint8); lon = ((np.arange(ww, dtype=np.float32) + .5) / ww * 360 - 180)
for y in range(0, h, 256): la = 90 - (np.arange(y, min(y + 256, h), dtype=np.float32) + .5) / h * 180; LO, LA = np.meshgrid(lon, la); e, _ = N.cached("world", lambda: N.T_("world_z4"))(LO, LA); land[y:y + 256] = (np.where(LA < -84.5, 1, np.clip(e / 16 + .3, 0, 1)) * 255).astype(np.uint8)
coast = cv2.morphologyEx((land > 127).astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); np.savez(H + "/data/world7.npz", day=d, lights=(li * 255).astype(np.uint8), glow=np.clip(gl * 255 * 1.6, 0, 255).astype(np.uint8), land=land, coast=coast); print(d.shape, land.mean())
