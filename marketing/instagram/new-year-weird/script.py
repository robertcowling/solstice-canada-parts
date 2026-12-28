"""The words, phrase by phrase, with where each is said: in voice/take1.wav, or in the file named fourth (new1: two lines recorded later; ogre: the ogre's own growl, from his clip). py script.py cuts voice/voice.wav and voice/marks.json. GAP: the silence before a phrase where the recording changes; AIR: extra silence before a paragraph."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
TAKE = [("hook", [("In one English village,", 0, 1.05), ("they see in the New Year", 1.38, 2.64), ("with burning barrels on their heads.", 2.64, 5.5), ("And that's not even the strangest.", 6.02, 7.56)]),
        ("oga", [("Start in Oga, Japan.", 8.24, 10.54), ("On New Year's Eve, ogres in straw coats", .02, 2.94, "new1"), ("come roaring into your house,", 2.94, 4.70, "new1"), ("with one question.", 4.70, 5.80, "new1"), ("Any crybabies in here?", .08, 2.40, "ogre")]),
        ("com", [("In Comănești, Romania,", 19.12, 20.94), ("the whole town fills with bears.", 21.26, 23.66), ("They're dancers, in real bear skins.", 24.0, 26.16), ("The bear drops dead,", 26.72, 28.02), ("then gets back up again.", 28.34, 29.66), ("Just like the year.", 30.16, 30.92)]),
        ("urn", [("In Urnäsch, Switzerland,", 31.82, 33.28), ("men dressed as bits of forest", 33.48, 35.4), ("go from farm to farm, yodelling.", 35.4, 37.76), ("Thirteen days later, they do it all again.", 6.94, 9.26, "new1"), ("Because on the old calendar,", 9.90, 11.32, "new1"), ("that's New Year's Eve.", 11.90, 12.94, "new1")]),
        ("all", [("Then Allendale, in Northumberland.", 44.08, 46.24), ("Forty-five men, each with", 46.56, 48.46), ("a burning whisky barrel on his head.", 48.46, 50.74), ("At midnight, they hurl them", 51.2, 52.84), ("onto the bonfire.", 52.84, 53.76)]),
        ("tal", [("And in Talca, Chile,", 54.46, 56.02), ("they open the cemetery.", 56.3, 57.58), ("Families bring chairs and candles,", 58.12, 60.38), ("and see in the New Year", 60.38, 62.04), ("beside the people they miss.", 62.04, 63.5)]),
        ("ask", [("So, where will you be at midnight?", 64.36, 66.9)]),
        ("print", [("This is Allendale, last New Year's Eve,", 67.9, 69.98), ("drawn from its weather.", 70.2, 71.3), ("We can draw that, or any other place,", 71.68, 73.78), ("any other day.", 74.04, 74.7), ("Warmsector.com.", 75.44, 76.38)])]
AIR = dict(oga=.25, tal=.55, ask=.4); GAP = {("oga", 1): .5, ("oga", 4): .5, ("com", 0): .9, ("urn", 3): .65, ("all", 0): .9}; START, TAIL = .3, 1.7
LINES = [(n, [p[0] for p in q]) for n, q in TAKE]
def marks(): return json.load(open(os.path.join(HERE, "voice/marks.json"), encoding="utf-8"))
if __name__ == "__main__":
    import wave, numpy as np; from scipy.io import wavfile; from scipy.signal import resample_poly; SR = 48000
    def load(n):
        w = wave.open(f"{HERE}/voice/{n}.wav"); assert w.getframerate() == 24000 and w.getnchannels() == 1; return resample_poly(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768, 2, 1)
    loud = lambda x: (lambda e: float(np.sqrt((e[e > .015] ** 2).mean())))(np.sqrt((x[:len(x) // 960 * 960].reshape(-1, 960) ** 2).mean(1)))
    Q = [(n, i, *p[:3], p[3] if len(p) > 3 else "take1") for n, q in TAKE for i, p in enumerate(q)]; X = {f: load(f) for f in {q[5] for q in Q}}; L0 = loud(X["take1"]); X = {f: x * (L0 * (1.25 if f == "ogre" else 1) / loud(x)) for f, x in X.items()}
    M = {n: [] for n, _ in TAKE}; out = np.zeros(100 * SR, np.float32); run = []; runs = []; t = START
    for q in Q:                                                                                          # unbroken stretches of one recording
        if run and q[5] == run[-1][5] and (q[0], q[1]) not in GAP and not (q[1] == 0 and q[0] in AIR): run.append(q)
        else: run = [q]; runs.append(run)
    for r in runs:
        n, i, _, p, _, f = r[0]; e = r[-1][4]; x = X[f]
        if r is not runs[0]: t += GAP[(n, i)] if (n, i) in GAP else p - prev + AIR[n]                       # the pause as she left it, and a little more
        lo, hi = max(p - .10, 0), min(e + .16, len(x) / SR); s = x[int(lo * SR):int(hi * SR)].copy(); k = int(.012 * SR); s[:k] *= np.linspace(0, 1, k); s[-4 * k:] *= np.linspace(1, 0, 4 * k); j = int((t - (p - lo)) * SR); out[j:j + len(s)] += s
        for g in r: M[g[0]].append([round(g[3] - p + t, 2), round(g[4] - p + t, 2)])
        t += e - p; prev = e
    M["dur"] = round(t + TAIL, 2); wavfile.write(HERE + "/voice/voice.wav", SR, out[:int(M["dur"] * SR)]); json.dump(M, open(HERE + "/voice/marks.json", "w"), indent=1); print({k: v if k == "dur" else (v[0][0], v[-1][1]) for k, v in M.items()})
