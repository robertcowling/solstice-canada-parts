"""fetch_disc.py: the whole face of the Earth in infrared, GOES-19, 02:30 to 03:40 GMT on 3 October 2026 (NOAA), to data/disc.npz."""
import numpy as np, abi, cv2, os
from concurrent.futures import ThreadPoolExecutor
LA, LO, Q = (-72, 72), (-152, 2), 22; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
def job(a):
    hh, m = a; f = abi.h5py.File(f"{D}/c13/{hh}{m}.nc", "r"); r = f["CMI"]; d = r[:]; bad = d == r.attrs["_FillValue"][0]; T = d.astype(np.float32) * r.attrs["scale_factor"][0] + r.attrs["add_offset"][0]; T[bad] = 300
    la = LA[1] - (np.arange((LA[1] - LA[0]) * Q) + .5) / Q; lo = LO[0] + (np.arange((LO[1] - LO[0]) * Q) + .5) / Q; lo, la = np.meshgrid(lo, la); x, y = abi.scan(la, lo, float(f["goes_imager_projection"].attrs["longitude_of_projection_origin"][0])); s = lambda v, k: float(f[v].attrs[k][0]); cx, cy = [((p - s(v, "add_offset")) / s(v, "scale_factor")).astype(np.float32) for p, v in ((x, "x"), (y, "y"))]
    return cv2.remap(T, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=300)
J = [("02", m) for m in "345"] + [("03", m) for m in "0123"]
with ThreadPoolExecutor(1) as p: A = list(p.map(job, J))
A = np.array([np.clip((300 - a) / 110 * 255, 0, 255) for a in A]).astype(np.uint8); np.savez_compressed(f"{D}/disc.npz", c=A, t=np.array([2.5 + i / 6 for i in range(7)]) + .08); cv2.imwrite(f"{D}/disc.jpg", cv2.resize(A[2], None, fx=.35, fy=.35, interpolation=cv2.INTER_AREA)); print(A.shape)
