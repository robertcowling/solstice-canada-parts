"""The words, phrase by phrase, with where each is said: in voice/take1.wav, or in the file named fourth (new1, new4, new6: lines recorded later; ogre: the ogre's own growl, from his clip). py script.py cuts voice/voice.wav and voice/marks.json. GAP: the silence before a phrase where the recording changes; AIR: extra silence before a paragraph."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
TAKE = [("hook", [("In one English village,", 0, 1.05), ("they see in the New Year", 1.38, 2.64), ("with burning barrels on their heads.", 2.64, 5.5), ("And that's not even the strangest.", 6.02, 7.56)]),
        ("oga", [("Start in Oga, Japan.", 0, 2.06, "new4"), ("Conveniently named.", 2.73, 3.62, "new4"), ("Because on New Year's Eve,", 3.80, 5.66, "new4"), ("ogres in straw coats", 6.06, 7.98, "new4"), ("come roaring into your house,", 8.05, 10.07, "new4"), ("with one question.", 10.08, 11.65, "new4"), ("Any crybabies in here?", .08, 2.40, "ogre")]),
        ("den", [("In Denmark,", 13.71, 14.62, "new4"), ("they all climb up onto the sofa.", 14.70, 16.73, "new4"), ("And on the stroke of midnight,", 17.41, 18.94, "new4"), ("everyone jumps.", 19.20, 20.50, "new4"), ("Into the New Year.", 21.27, 22.34, "new4"), ("For luck.", 22.94, 23.42, "new4")]),
        ("urn", [("In Urnäsch, Switzerland,", 31.82, 33.28), ("men dressed as bits of forest", 33.48, 35.4), ("go from farm to farm, yodelling.", 35.4, 37.76), ("Thirteen days later, they do it all again.", 6.94, 9.26, "new1"), ("Because on the old calendar,", 9.90, 11.32, "new1"), ("that's New Year's Eve.", 11.90, 12.94, "new1")]),
        ("all", [("Then Allendale, in the UK.", 25.35, 27.21, "new4"), ("Forty-five men, each with", 27.68, 30.42, "new4"), ("a burning whisky barrel on his head.", 30.45, 33.0, "new4"), ("At midnight, they hurl them", 51.2, 52.84), ("onto the bonfire.", 52.84, 53.76)]),
        ("tal", [("And in Talca, Chile,", 54.46, 56.02), ("they open the cemetery.", 56.3, 57.58), ("Families bring chairs and candles,", 58.12, 60.38), ("and see in the New Year", 60.38, 62.04), ("beside the people they miss.", 62.04, 63.5)]),
        ("eas", [("And last of all,", 0, 1.21, "new6"), ("Eastport, Maine.", 1.47, 3.12, "new6"), ("At midnight, they lower", 3.64, 5.14, "new6"), ("a giant sardine into the town square.", 5.14, 8.18, "new6"), ("And then, everyone kisses it.", 8.88, 10.43, "new6")]),
        ("ask", [("So, where will you be at midnight?", 64.36, 66.9)]),
        ("print", [("This is Allendale, last New Year's Eve,", 67.9, 69.98), ("drawn from its weather.", 70.2, 71.3), ("We can draw that, or any other place,", 71.68, 73.78), ("any other day.", 74.04, 74.7), ("Warmsector.com.", 75.44, 76.38)])]
AIR = dict(tal=.55, ask=.4); GAP = {("oga", 0): .75, ("oga", 6): .5, ("den", 0): .9, ("urn", 0): .9, ("urn", 3): 2.3, ("all", 0): .9, ("all", 3): .5, ("eas", 0): 1.35, ("ask", 0): 1.15}; START, TAIL = .3, 1.7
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
