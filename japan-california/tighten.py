"""tighten.py: takes fractions of a second out of pauses near the start without redrawing the film. Each row: first frame, end frame, frames removed.
py tighten.py --draw i n : redraws only those moments, retimed smoothly -> work/trim/.   py tighten.py --voice : voice, marks and words to match -> voice/cut/voice_t.wav, data/marks_t.json, data/words_t.json"""
import json, os, subprocess, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); FPS = 30
CUTS = [(50, 71, 5), (112, 162, 16), (192, 222, 11), (336, 354, 4), (512, 570, 26), (631, 655, 8), (711, 732, 6), (781, 815, 11), (859, 889, 9), (979, 1001, 5), (1126, 1160, 10), (1241, 1277, 11)]
GONE = sum(c[2] for c in CUTS)
def src(c): a, b, r = c; k = b - a - r; u = np.arange(k) / k; return (a + np.arange(k) + r * u * u * (3 - 2 * u)) / FPS
def new(t):                           # film time before -> after
    s = 0
    for a, b, r in CUTS:
        if t * FPS >= b: s += r
        elif t * FPS > a: q = src((a, b, r)); return float(np.interp(t, np.append(q, b / FPS), (a - s + np.arange(len(q) + 1)) / FPS))
    return t - s / FPS
if __name__ == "__main__" and sys.argv[1] == "--draw":
    import cv2, imageio_ffmpeg, film as F; cv2.setNumThreads(3); i, n = int(sys.argv[2]), int(sys.argv[3]); os.makedirs(H + "/work/trim", exist_ok=True)
    for c in CUTS[i::n]:
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{F.W}x{F.H}", "-r", "30", "-i", "-", "-c:v", "libx264rgb", "-preset", "veryfast", "-crf", "10", f"{H}/work/trim/t_{c[0]}.mp4"], stdin=subprocess.PIPE)
        for t in src(c): p.stdin.write(F.frame(float(t)).tobytes())
        p.stdin.close(); assert p.wait() == 0; print(c, flush=True)
elif __name__ == "__main__":
    from scipy.io import wavfile
    sr, x = wavfile.read(H + "/voice/cut/voice.wav"); out, p = [], 0
    for a, b, r in CUTS:
        m, h = (a + b) * sr // (2 * FPS), r * sr // (2 * FPS); z = x[m - h:m + h]; assert np.abs(z).max() < 200, (a, np.abs(z).max()); out.append(x[p:m - h]); p = m + h
    y = np.concatenate(out + [x[p:]]); wavfile.write(H + "/voice/cut/voice_t.wav", sr, y); M = json.load(open(H + "/data/marks.json")); W = json.load(open(H + "/data/words.json", encoding="utf8"))
    json.dump({k: round(new(v), 3) for k, v in M.items()}, open(H + "/data/marks_t.json", "w")); json.dump([[round(new(a), 3), round(new(b), 3), w] for a, b, w in W], open(H + "/data/words_t.json", "w", encoding="utf8"), ensure_ascii=False); print("out", GONE / FPS, "voice", len(y) / sr)
