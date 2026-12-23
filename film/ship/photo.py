"""photo.py: a real storm for the ship's horizon, from a photograph: 'Thunderhead' by Nicholas_T (Flickr, CC BY 2.0), cut from its sky, its colour taken out, then lit from eight places inside.
    -> data/ship/cloud.npz: moon (the cloud's own light and shade), al (what is cloud), L (one light each)"""
import os, cv2, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data"); f32 = np.float32; bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
a = cv2.imread(f"{D}/cb/storm.jpg")[96:440, :, ::-1]; Z = 2; a = cv2.resize(cv2.fastNlMeansDenoisingColored(a, None, 3, 5, 5, 15), None, fx=Z, fy=Z, interpolation=cv2.INTER_LANCZOS4).astype(f32) / 255; H, W = a.shape[:2]; y, x = np.mgrid[0:H, 0:W].astype(f32) / Z; y += 96
lin = a ** 2.2; lum = lin @ np.array((.35, .45, .20), f32); warm = (a[..., 0] - a[..., 2] * .92) + .25 * (a[..., 1] - .35); al = sm(bl(warm, 1.6), .06, .30)
al *= 1 - sm(x - (900 + (y - 200) * .1), 0, 50) * (1 - sm(y, 330, 380)); al *= sm(y - np.interp(x, (0, 200, 260, 320, 470, 600, 760, 905, 1024), (355, 325, 215, 180, 145, 140, 155, 185, 300)).astype(f32), -10, 14)      # keep the storm; leave the loose cloud
al *= sm(x, 0, 200) * (1 - sm(x, 880, 1024))
sh = lum / (bl(lum, 60) + .10); de = np.clip(sh, 0, 2.6); moon = np.clip(.55 * lum / np.percentile(lum[al > .8], 97) + .28 * de, 0, 1.25); moon = moon + (moon - bl(moon, 2.2)) * .55
L = []
for cx, cy, r in ((560, 300, 95), (470, 330, 80), (640, 325, 85), (700, 270, 90), (400, 260, 90), (590, 215, 100), (520, 390, 75), (760, 330, 80)):
    d = np.hypot((x - cx), (y - cy) * 1.15); g = np.exp(-(d / r) ** 1.6) + .28 * np.exp(-(d / (r * 2.6)) ** 1.5); L.append((g * (.12 + .62 * de ** 1.25 * .7 + .18 * moon) * al * .42).astype(f32))
np.savez_compressed(f"{D}/ship/cloud.npz", moon=np.clip(moon, 0, 1.3).astype(f32) * al, al=al.astype(f32), L=np.stack(L)); cv2.imwrite(f"{D}/qp.jpg", np.vstack([np.hstack([moon * al, al]), np.hstack([moon * al * .25 + L[0] * 2, moon * al * .25 + L[5] * 2])]).clip(0, 1) ** .6 * 255)
