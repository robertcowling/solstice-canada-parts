"""fetch_abi.py: the afternoon of 2 October 2026 over the lake, GOES-19 bands 1, 2, 3 (NOAA), to data/abi/."""
import sys, os, numpy as np, abi
from concurrent.futures import ThreadPoolExecutor
BOX, Q = (6.2, 13.2, -74.2, -68.8), 240; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/abi"); os.makedirs(O, exist_ok=True)
def job(a):
    hm, b = a; p = f"{O}/{hm}_{b}.npy"
    if os.path.exists(p): return 0
    for k in range(3):
        try: ks = abi.keys(f"ABI-L1b-RadF/2026/275/{hm[:2]}/OR_ABI-L1b-RadF-M6C0{b}_G19_s2026275{hm[:3]}"); d = abi.crop(ks[0], BOX, Q if b == 2 else Q // 2); np.save(p, np.clip(d * 40000, 0, 65535).astype(np.uint16)); return 1
        except Exception as e: err = e
    print(a, repr(err)[:150]); return 0
if __name__ == "__main__":
    T = [f"{h:02d}{m}0" for h in range(int(sys.argv[1]), int(sys.argv[2])) for m in range(6)]
    with ThreadPoolExecutor(8) as p: print(sum(p.map(job, [(t, b) for t in T for b in (1, 2, 3)])))
