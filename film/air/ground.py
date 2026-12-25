"""ground.py: real ground for the flying shots. Heights: Terrain Tiles (AWS). Colour: Sentinel-2 cloudless 2016 by EOX (CC BY 4.0). Nested patches, fine near the jet and coarse to the horizon."""
import math, os, time, urllib.request, concurrent.futures as cf
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); f = np.float32; R = 6371000.
S2 = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"; DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
yt = lambda la, n: (1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * n
def mosaic(url, z, box, name):
    """-> picture, and its place in world pixels (x0, y0)"""
    la0, la1, lo0, lo1 = box; n = 2 ** z; a, b = int((lo0 + 180) / 360 * n), int((lo1 + 180) / 360 * n); c, d = int(yt(la1, n)), int(yt(la0, n)); p = f"{HERE}/tiles/{name}_{z}_{a}_{c}_{b}_{d}.npy"; os.makedirs(HERE + "/tiles", exist_ok=True)
    if os.path.exists(p): return np.load(p, mmap_mode="r"), a * 256, c * 256
    def get(k):
        e = None
        for i in range(6):
            try: return k, cv2.imdecode(np.frombuffer(urllib.request.urlopen(urllib.request.Request(url.format(z=z, x=k[0], y=k[1]), headers={"User-Agent": "terrain-render/1.0"}), timeout=40).read(), np.uint8), 1)
            except Exception as x: e = x; time.sleep(1 + 2 * i)
        raise RuntimeError(f"tile {k} {e}")
    M = np.zeros(((d - c + 1) * 256, (b - a + 1) * 256, 3), np.uint8)
    with cf.ThreadPoolExecutor(8) as ex:
        for (x, y), t in ex.map(get, [(x, y) for x in range(a, b + 1) for y in range(c, d + 1)]): M[(y - c) * 256:(y - c + 1) * 256, (x - a) * 256:(x - a + 1) * 256] = t
    if name == "dem": M = (M[..., 2].astype(f) * 256 + M[..., 1] + M[..., 0].astype(f) / 256 - 32768)
    np.save(p, M); return M, a * 256, c * 256
def heights(z, box, la, lo, blur=.7):
    M, x0, y0 = mosaic(DEM, z, box, "dem"); n = 2 ** z * 256; M = cv2.GaussianBlur(np.asarray(M), (0, 0), blur); return cv2.remap(M, ((lo + 180) / 360 * n - x0 - .5).astype(f), (yt(la, n) - y0 - .5).astype(f), cv2.INTER_LINEAR)
class Place:
    """flat axes in metres at (la0, lo0): x east, y north, z up, with the Earth's curve taken off"""
    def __init__(s, la0, lo0): s.la0, s.lo0 = la0, lo0; s.c = math.cos(math.radians(la0))
    def xy(s, la, lo): return np.radians(lo - s.lo0) * R * np.cos(np.radians(la)), np.radians(la - s.la0) * R
    def xyz(s, la, lo, h): x, y = s.xy(la, lo); return x, y, h - (x * x + y * y) / (2 * R)
def patches(P, levels):
    """levels, finest first: (half width deg, dem zoom, colour zoom, points across). Yields vertices, faces, uvs, picture."""
    prev = None
    for i, (hw, zd, zc, n) in enumerate(levels):
        hl = hw / P.c; box = (P.la0 - hw, P.la0 + hw, P.lo0 - hl, P.lo0 + hl); la, lo = np.meshgrid(np.linspace(box[1], box[0], n), np.linspace(box[2], box[3], n), indexing="ij"); big = (box[0] - .05, box[1] + .05, box[2] - .05, box[3] + .05); h = heights(zd, big, la, lo)
        if i + 1 < len(levels):                      # the rim takes the next patch's heights, so no gap shows
            H2, Z2, _, n2 = levels[i + 1]; e = np.maximum(np.abs(la - P.la0) / hw, np.abs(lo - P.lo0) / hl); k = np.clip((e - .90) / .08, 0, 1); k = k * k * (3 - 2 * k); b2 = (P.la0 - H2 - .05, P.la0 + H2 + .05, P.lo0 - H2 / P.c - .05, P.lo0 + H2 / P.c + .05); h = h * (1 - k) + (heights(Z2, b2, la, lo)) * k + 4 * k
        if prev: m = np.maximum(np.abs(la - P.la0) / prev, np.abs(lo - P.lo0) / (prev / P.c)); h = h - 900 * np.clip((.985 - m) / .04, 0, 1)      # dives under the finer patch, so no slit shows
        x, y, z = P.xyz(la, lo, h); v = np.stack([x, y, z], -1).reshape(-1, 3).astype(f); I = np.arange(n * n).reshape(n, n); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4)
        if prev: m = m.reshape(-1) < .925; q = q[~m[q].all(1)]
        T, tx, ty = mosaic(S2, zc, box, "s2"); N = 2 ** zc * 256; uv = np.stack([((lo + 180) / 360 * N - tx) / T.shape[1], 1 - (yt(la, N) - ty) / T.shape[0]], -1).reshape(-1, 2).astype(f); prev = hw; yield v, q.astype(np.int32), uv, np.asarray(T)
