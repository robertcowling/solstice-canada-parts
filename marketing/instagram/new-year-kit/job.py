"""Runner job. job.txt: 'full' or 'still', then europe:t,t,t usa:t,t. py job.py i out"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); i, out = int(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True); os.chdir(H); j = open("job.txt").read().split(); R = lambda *q, **k: subprocess.check_call([sys.executable, *q], **k)
if not os.path.exists("../new-year-light/data/world7.npz"): R("../new-year-light/prep7.py")
if j[0] == "full":
    for f in j[1:]:
        if i == 0: R(f"../new-year-{f}/{f}.py", "cover", f"{out}/{f}-cover.jpg")
        R(f"../new-year-{f}/{f}.py", "chunk", str(i), "20", f"{out}/{f}{i:02d}.mp4")
elif j[0] == "one":                                                                                       # one 13 europe usa: redraw one piece, a film to a runner
    if i < len(j) - 2: f = j[2 + i]; R(f"../new-year-{f}/{f}.py", "chunk", j[1], "20", f"{out}/{f}{int(j[1]):02d}.mp4")
elif j[0] == "still":
    T = [(q.split(":")[0], t) for q in j[1:] for t in q.split(":")[1].split(",")][i::20]
    for f in ("europe", "usa"):
        t = [x for g, x in T if g == f]
        if t: os.makedirs(f"{out}/{f}", exist_ok=True); R(f"../new-year-{f}/{f}.py", "still", f"{out}/{f}", *t)
