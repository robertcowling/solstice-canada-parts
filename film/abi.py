"""abi.py: real GOES-19 pictures of the lake (NOAA, public domain), read in small pieces straight from the open archive.
    crop(key) -> reflectance or temperature on a lat/lon grid"""
import re, urllib.request, numpy as np, h5py, fsspec, cv2
B = "https://noaa-goes19.s3.amazonaws.com/"
def keys(prefix):
    x = urllib.request.urlopen(f"{B}?list-type=2&prefix={prefix}", timeout=30).read().decode(); return re.findall(r"<Key>([^<]+)</Key>", x)
def scan(lat, lon, lon0):
    a, b, H = 6378137., 6356752.31414, 42164160.; p, l = np.radians(lat), np.radians(np.asarray(lon) - lon0); e2 = 1 - (b / a) ** 2; pc = np.arctan((b / a) ** 2 * np.tan(p)); rc = b / np.sqrt(1 - e2 * np.cos(pc) ** 2)
    sx = H - rc * np.cos(pc) * np.cos(l); sy = -rc * np.cos(pc) * np.sin(l); sz = rc * np.sin(pc); return np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), np.arctan(sz / sx)
def openf(key): return h5py.File(fsspec.filesystem("http").open(B + key, block_size=2 ** 19, cache_type="readahead"), "r")
def crop(key, box, q):
    """box = lat0, lat1, lon0, lon1; q = pixels a degree. Radiance, already scaled to reflectance (bands 1 to 6)."""
    f = openf(key); la = box[1] - (np.arange(int((box[1] - box[0]) * q)) + .5) / q; lo = box[2] + (np.arange(int((box[3] - box[2]) * q)) + .5) / q; lo, la = np.meshgrid(lo, la); x, y = scan(la, lo, float(f["goes_imager_projection"].attrs["longitude_of_projection_origin"][0]))
    vx, vy = f["x"], f["y"]; sc = lambda v, k: float(v.attrs[k][0]); cx, cy = (x - sc(vx, "add_offset")) / sc(vx, "scale_factor"), (y - sc(vy, "add_offset")) / sc(vy, "scale_factor"); x0, x1, y0, y1 = int(cx.min()) - 3, int(cx.max()) + 4, int(cy.min()) - 3, int(cy.max()) + 4
    r = f["Rad"]; d = r[y0:y1, x0:x1]; bad = d == r.attrs["_FillValue"][0]; d = d.astype(np.float32) * sc(r, "scale_factor") + sc(r, "add_offset"); d[bad] = 0; d *= float(f["kappa0"][()]); return cv2.remap(d, (cx - x0).astype(np.float32), (cy - y0).astype(np.float32), cv2.INTER_CUBIC)
