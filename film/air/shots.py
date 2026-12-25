"""shots.py: where the jet and the camera are, for any film second. Camera and look-at are in the jet's own level axes: x ahead, y to its left, z up (metres)."""
import json, math, os
import ground as GR
HERE = os.path.dirname(os.path.abspath(__file__)); M = json.load(open(HERE + "/../data/marks.json")); WORDS = json.load(open(HERE + "/../data/words.json", encoding="utf-8")); word = lambda w, a=0.: next(x for x, y, s in WORDS if s.lower().startswith(w) and x >= a)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
mix = lambda a, b, k: tuple(x + (y - x) * k for x, y in zip(a, b))
SUN = (112, 19)
PLACES = {"everest": dict(at=(27.93, 87.00), sun=SUN, levels=[(.32, 12, 13, 1700), (1.1, 10, 11, 1300), (4.2, 8, 9, 1100)], gain=1.0, sat=.92),
          "plains": dict(at=(26.74, 86.76), sun=SUN, levels=[(.15, 12, 14, 900), (.5, 11, 12, 1100), (1.5, 10, 10, 1200), (4.2, 8, 9, 1000)], gain=1.45, sat=1.10),
          "namtso": dict(at=(30.53, 90.72), sun=SUN, levels=[(.19, 12, 14, 1400), (.55, 11, 12, 1100), (1.5, 9, 10, 1000), (4.2, 8, 9, 900)], gain=1.1, sat=.92),
          "makalu": dict(at=(27.88, 87.02), sun=SUN, levels=[(.17, 13, 14, 1700), (.5, 11, 12, 1100), (1.4, 10, 10, 1100), (4.2, 8, 9, 900)], gain=.95, sat=.85)}
A0, A1 = M["closed"] - .25, M["down"] - .08; B1 = M["ground"] - .10; C1 = word("and", M["ground"] + 1.5) - .1; D0, D1 = M["rough"] - .1, word("few", M["rough"]) - .45
DROP = word("pilots", M["down"]) - .15; FT = .3048
def altitude(t): return (38000 - 28000 * ez(t, DROP, DROP + 2.7)) * FT
def put(K, la, lo, h): P = GR.Place(*PLACES[K]["at"]); return [float(v) for v in P.xyz(la, lo, h)]
KMX, KMY = 1 / 98200., 1 / 111200.
def at(t):
    if t < A1:                                       # above Everest, seen from Nepal
        s = t - A0; k = ez(s, -2, A1 - A0 + 2); return dict(place="everest", pos=put("everest", 27.800, 87.025 + 240 * s * KMX, 38000 * FT), heading=90, pitch=2.4, roll=-2 + 1.2 * math.sin(s * .8), cam=mix((62, -82, -9), (40, -90, -13), k), look=mix((0, 0, 1), (-1, 0, 2), k), fov=44, shift=-.20)
    if t < B1:                                       # the drop, over the plains of Nepal
        s = t - A1; h = altitude(t); v = (altitude(t + .15) - altitude(t - .15)) / .3; k = ez(t, A1, B1); u = ez(t, DROP - .3, DROP + 1.0) * (1 - ez(t, DROP + 2.0, DROP + 3.4)); return dict(place="plains", pos=put("plains", 26.63, 86.76 + 250 * s * KMX, h), heading=90, pitch=2 - 15 * u, roll=-9 * u - 1, cam=mix(mix((64, -82, -4), (34, -94, 9), k), (50, -84, 26), u * .8), look=(-1, 0, 0), fov=46, shift=-.17, cant=4 * u)
    if t < C1:                                       # the plateau: over the snow wall to Namtso
        s = t - B1; k = ez(s, -.8, C1 - B1 + .8); return dict(place="namtso", pos=put("namtso", 30.47, 90.76 + 200 * s * KMX, 8900 - 90 * s), heading=90, pitch=-1.5, roll=-4 + 2.0 * math.sin(s * .9), cam=mix((60, -84, -5), (40, -92, -7), k), look=(-1, 0, 1), fov=46, shift=-.20)
    s = t - D0; sh = lambda a, b: math.sin(s * a + b); b = 5 * sh(4.6, .3) + 2.6 * sh(8.3, 1.1); return dict(place="makalu", pos=[a + b_ for a, b_ in zip(put("makalu", 27.79 + 235 * s * KMY * .80, 87.10 - 235 * s * KMX * .6, 9500), (0, 0, .4 * b))], heading=323, pitch=2 + 1.3 * sh(5.3, .9), roll=8 * sh(3.7, 0) + 2.4 * sh(8.1, 1.), cam=(-100 + 7 * s, 34 + 1.2 * sh(3, 0), 24 + .8 * sh(6.1, 1)), look=(10, 0, -5), fov=46, shift=-.16, cant=1.6 * sh(3.6, 2.))
def frames(): return sorted({k for a, b in ((A0 - .04, C1 + .25), (D0 - .04, D1 + .25)) for k in range(math.floor(a * 30), math.ceil(b * 30) + 1)})
if __name__ == "__main__":
    import sys
    F = frames(); i, n = map(int, sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1); print(" ".join(f"{k / 30:.5f}" for k in F[len(F) * i // n:len(F) * (i + 1) // n]))
