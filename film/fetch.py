"""fetch.py: NASA imagery for the 2027 story: Blue Marble by day, Black Marble city lights by night, terrain height. No keys.
World at 30 pixels a degree, and a sharper patch for each stop."""
import io, math, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
#            lon0 lon1 lat0 lat1 ppd
BOX = dict(world=(-180, 180, -90, 90, 30), aus=(110, 158, -46, -8, 80), jap=(126, 150, 28, 48, 100), ind=(66, 98, 5, 37, 90), eth=(28, 52, -2, 22, 80), spa=(-12, 8, 34, 48, 110), uk=(-12, 8, 48, 62, 128), nyc=(-84, -64, 34, 48, 110), kir=(-159, -156, 0.5, 3.5, 240), sam=(-174, -168, -16, -12, 160))
def get(u):
    for _ in range(6):
        try: return urllib.request.urlopen(u, timeout=90).read()
        except Exception as e: err = e
    raise err
def gibs(k, layer, sub):
    p = f"{D}/{sub}/{k}.jpg"
    if os.path.exists(p): return
    x0, x1, y0, y1, q = BOX[k]; W, H = round((x1 - x0) * q), round((y1 - y0) * q); n, m = math.ceil(W / 1800), math.ceil(H / 1800); dl, dp = (x1 - x0) / n, (y1 - y0) / m; bw, bh = round(W / n), round(H / m)
    def one(a):
        i, j = a; X, Y = x0 + i * dl, y1 - j * dp; return np.asarray(Image.open(io.BytesIO(get("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326"
            f"&BBOX={Y - dp},{X},{Y},{X + dl}&WIDTH={bw}&HEIGHT={bh}&STYLES=&FORMAT=image/jpeg&LAYERS={layer}&TIME=2016-01-01"))).convert("RGB"))
    with ThreadPoolExecutor(4) as ex: t = list(ex.map(one, [(i, j) for j in range(m) for i in range(n)]))
    Image.fromarray(np.vstack([np.hstack(t[j * n:(j + 1) * n]) for j in range(m)])).save(p, quality=90); print(sub, k, W, H, flush=True)
def tile(a):
    z, x, y = a; r = np.asarray(Image.open(io.BytesIO(get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"))).convert("RGB"), np.float32); return r[..., 0] * 256 + r[..., 1] + r[..., 2] / 256 - 32768
def dem(k, z):
    p = f"{D}/h_{k}.npz"
    if os.path.exists(p): return
    x0, x1, y0, y1, q = BOX[k]; y0, y1 = max(y0, -84.9), min(y1, 84.9); n = 2 ** z; fx = lambda lo: (lo + 180) / 360 * n; fy = lambda la: (1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * n; a, b, c, d = int(fx(x0)), int(fx(x1 - 1e-6)), int(fy(y1)), int(fy(y0))
    with ThreadPoolExecutor(12) as ex: t = list(ex.map(tile, [(z, x, y) for y in range(c, d + 1) for x in range(a, b + 1)]))
    m = b - a + 1; e = np.vstack([np.hstack(t[i:i + m]) for i in range(0, len(t), m)]); X0, X1, Y0, Y1, _ = BOX[k]; q2 = 10 if k == "world" else min(q, 60)
    lo = X0 + (np.arange(round((X1 - X0) * q2)) + .5) / q2; la = np.clip(Y1 - (np.arange(round((Y1 - Y0) * q2)) + .5) / q2, -84.9, 84.9); X, Y = np.meshgrid((fx(lo) - a) * 256 - .5, (fy(la) - c) * 256 - .5)
    np.savez_compressed(p, h=cv2.remap(e, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_AREA).astype(np.int16)); print("dem", k, X.shape, flush=True)
if __name__ == "__main__":
    for k in BOX: gibs(k, "VIIRS_Black_Marble", "night"); gibs(k, "BlueMarble_ShadedRelief_Bathymetry", "day")
    dem("world", 4)
    for k, z in dict(aus=5, jap=6, ind=6, eth=6, spa=6, uk=7, nyc=6, kir=8, sam=8).items(): dem(k, z)
    print("all done")
