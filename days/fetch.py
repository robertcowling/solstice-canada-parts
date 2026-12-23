"""Hourly ERA5 2 m temperature and rain at Bristol's grid point, 1940 to now, one file per decade; and the shop's public price."""
import json, sys, time, urllib.request, urllib.parse, os
os.makedirs("out", exist_ok=True)
def get(u):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=180).read()
        except Exception as e: print(u[:90], e, flush=True); time.sleep(65)
for a in range(1940, 2030, 10):
    b = min(a + 9, 2026); end = f"{b}-12-31" if b < 2026 else "2026-12-15"
    q = dict(latitude=51.5, longitude=-2.5, start_date=f"{a}-01-01", end_date=end, hourly="temperature_2m,precipitation", models="era5", elevation="nan", cell_selection="nearest", timezone="GMT", timeformat="unixtime")
    r = get("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)); open(f"out/{a}.json", "wb").write(r); d = json.loads(r); print(a, d["latitude"], d["longitude"], d.get("elevation"), len(d["hourly"]["time"]), flush=True); time.sleep(12)
r = get("https://warmsector.com/products/a-life-in-days.json")
if r: open("out/product.json", "wb").write(r); print([(v["title"], v["price"]) for v in json.loads(r)["product"]["variants"]][:12])
