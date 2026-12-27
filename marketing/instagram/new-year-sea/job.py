"""Runner job: job.txt says 'full', or lists times for test stills. py job.py i out"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); i, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True); os.chdir(H); j = open("job.txt").read().split(); R = lambda *q: subprocess.check_call([sys.executable, *q])
if not os.path.exists("../new-year-light/data/world7.npz"): R("../new-year-light/prep7.py")
if not os.path.exists("data/hi.npz"): R("prep_sea.py")
import film
if i == 0: film.cover().save(out + "/cover.jpg", quality=95)
if j[0] == "full": R("film.py", "chunk", str(i), "20", f"{out}/p{i:02d}.mp4")
elif j[i::20]: R("film.py", "still", out, *j[i::20])
open(f"{out}/done{i}.txt", "w").write("ok")
