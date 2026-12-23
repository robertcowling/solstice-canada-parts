"""fetch_ship.py: the sailing ship from Poly Haven (CC0): 'Ship Pinnace' by James Ray Cock, Rico Cilliers, Nicolo Zubbini and Yann Kervran. -> data/ship/pinnace/"""
import json, os, sys, urllib.request as U
from concurrent.futures import ThreadPoolExecutor
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/ship/pinnace"); R = sys.argv[1] if len(sys.argv) > 1 else "4k"; op = lambda u: U.urlopen(U.Request(u, headers={"User-Agent": "python"}), timeout=90).read()
g = json.loads(op("https://api.polyhaven.com/files/ship_pinnace"))["gltf"][R]["gltf"]; J = [("ship.gltf", g["url"])] + [(k, v["url"]) for k, v in g["include"].items()]
def one(j):
    p = os.path.join(O, j[0])
    if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); b = op(j[1]); open(p, "wb").write(b)
    return os.path.getsize(p)
with ThreadPoolExecutor(6) as P: s = list(P.map(one, J)); print(len(s), "files", sum(s) >> 20, "MB")
