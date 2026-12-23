pip install -q h5py fsspec aiohttp requests; mkdir -p data/c13
python - <<'P' > l
import abi
for hh,m in [("02",m) for m in "345"]+[("03",m) for m in "0123"]: print(abi.B+abi.keys(f"ABI-L2-CMIPF/2026/276/{hh}/OR_ABI-L2-CMIPF-M6C13_G19_s2026276{hh}{m}")[0], f"{hh}{m}.nc")
P
while read u n; do curl -s -o data/c13/$n $u & done < l; wait; python fetch_disc.py; cp data/disc.npz data/disc.jpg ../out/
