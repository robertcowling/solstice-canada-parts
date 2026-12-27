"""The words, phrase by phrase, with where each is said in voice/take1.wav. py script.py cuts voice/voice.wav and voice/marks.json: the take as she spoke it, with a little more air before the turn to Japan, the cemetery and the question."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
TAKE = [("hook", [("In one English village,", 0, 1.05), ("they see in the New Year", 1.38, 2.64), ("with burning barrels on their heads.", 2.64, 5.5), ("And that's not even the strangest.", 6.02, 7.56)]),
        ("oga", [("Start in Oga, Japan.", 8.24, 10.54), ("On New Year's Eve, ogres in straw coats", 11.0, 13.76), ("come roaring into your house,", 13.76, 15.72), ("and ask if there are any crybabies in.", 15.72, 18.12)]),
        ("com", [("In Comănești, Romania,", 19.12, 20.94), ("the whole town fills with bears.", 21.26, 23.66), ("They're dancers, in real bear skins.", 24.0, 26.16), ("The bear drops dead,", 26.72, 28.02), ("then gets back up again.", 28.34, 29.66), ("Just like the year.", 30.16, 30.92)]),
        ("urn", [("In Urnäsch, Switzerland,", 31.82, 33.28), ("men dressed as bits of forest", 33.48, 35.4), ("go from farm to farm, yodelling.", 35.4, 37.76), ("Thirteen days later, they do it all again.", 38.38, 40.6), ("They never quite let go", 41.04, 42.24), ("of the old calendar.", 42.24, 43.24)]),
        ("all", [("Then Allendale, in Northumberland.", 44.08, 46.24), ("Forty-five men, each with", 46.56, 48.46), ("a burning whisky barrel on his head.", 48.46, 50.74), ("At midnight, they hurl them", 51.2, 52.84), ("onto the bonfire.", 52.84, 53.76)]),
        ("tal", [("And in Talca, Chile,", 54.46, 56.02), ("they open the cemetery.", 56.3, 57.58), ("Families bring chairs and candles,", 58.12, 60.38), ("and see in the New Year", 60.38, 62.04), ("beside the people they miss.", 62.04, 63.5)]),
        ("ask", [("So, where will you be at midnight?", 64.36, 66.9)]),
        ("print", [("This is Allendale, last New Year's Eve,", 67.9, 69.98), ("drawn from its weather.", 70.2, 71.3), ("We can draw that, or any other place,", 71.68, 73.78), ("any other day.", 74.04, 74.7), ("Warmsector.com.", 75.44, 76.38)])]
AIR = dict(oga=.25, tal=.55, ask=.4); START, TAIL = .3, 1.7
LINES = [(n, [p[0] for p in q]) for n, q in TAKE]
def marks(): return json.load(open(os.path.join(HERE, "voice/marks.json"), encoding="utf-8"))
if __name__ == "__main__":
    import wave, numpy as np; from scipy.io import wavfile; from scipy.signal import resample_poly
    w = wave.open(HERE + "/voice/take1.wav"); sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16); x = resample_poly(x.astype(np.float32) / 32768, 2, 1); sr *= 2; M = {}; d = START; out = np.zeros(int(90 * sr), np.float32); cuts = [0.]; add = [START]
    for n, q in TAKE:
        if n in AIR:                                                                                     # cut in the quietest 20 ms of the pause before this paragraph
            a = q[0][1]; e = np.array([np.abs(x[int(s * sr):int((s + .02) * sr)]).mean() for s in np.arange(a - .6, a - .12, .01)]); cuts.append(a - .6 + .01 * int(e.argmin()) + .01); d += AIR[n]; add.append(d)
        M[n] = [[round(p + d, 2), round(r + d, 2)] for _, p, r in q]
    for i, c in enumerate(cuts):
        e = cuts[i + 1] if i + 1 < len(cuts) else len(x) / sr; s = x[int(c * sr):int(e * sr)].copy(); f = int(.012 * sr); s[:f] *= np.linspace(0, 1, f); s[-f:] *= np.linspace(1, 0, f); k = int((c + add[i]) * sr); out[k:k + len(s)] += s
    M["dur"] = round(M["print"][-1][1] + TAIL, 2); wavfile.write(HERE + "/voice/voice.wav", sr, out[:int(M["dur"] * sr)]); json.dump(M, open(HERE + "/voice/marks.json", "w"), indent=1); print(cuts, add, {k: v if k == "dur" else (v[0][0], v[-1][1]) for k, v in M.items()})
