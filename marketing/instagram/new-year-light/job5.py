"""Runner job: job5.txt says 'full', or lists times for test stills. py job5.py i out"""
import os, sys, subprocess
H = os.path.dirname(os.path.abspath(__file__)); i, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True); j = open(os.path.join(H, "job5.txt")).read().split(); os.chdir(H)
if j[0] == "full": sys.exit(subprocess.call([sys.executable, "film5.py", "chunk", str(i), "20", os.path.join(out, f"p{i:02d}.mp4")]))
import film5
from PIL import Image
for t in j[i::20]: Image.fromarray(film5.frame(float(t))).resize((720, 1280), Image.LANCZOS).save(os.path.join(out, f"t{float(t):06.2f}.jpg"), quality=93)
open(os.path.join(out, f"done{i}.txt"), "w").write("ok")
