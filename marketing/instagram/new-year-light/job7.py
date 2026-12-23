"""Runner job: job7.txt says 'full', or lists times for test stills. py job7.py i out"""
import os, sys, subprocess
H = os.path.dirname(os.path.abspath(__file__)); i, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True); j = open(os.path.join(H, "job7.txt")).read().split(); os.chdir(H)
if not os.path.exists("data/world7.npz"): subprocess.check_call([sys.executable, "prep7.py"])
if j[0] == "full":
    if i == 0: import film7; film7.cover().save(os.path.join(out, 'cover.jpg'), quality=95)
    sys.exit(subprocess.call([sys.executable, "film7.py", "chunk", str(i), "20", os.path.join(out, f"p{i:02d}.mp4")]))
import film7
from PIL import Image
if i == 0: film7.cover().save(os.path.join(out, 'cover.jpg'), quality=95)
for t in j[i::20]: Image.fromarray(film7.frame(float(t))).resize((720, 1280), Image.LANCZOS).save(os.path.join(out, f"t{float(t):06.2f}.jpg"), quality=93)
open(os.path.join(out, f"done{i}.txt"), "w").write("ok")
