"""shots.py: where the jet and the camera are, for any film second. Camera and look-at are in the jet's own level axes: x ahead, y to its left, z up (metres)."""
import json, math, os
import ground as GR
HERE = os.path.dirname(os.path.abspath(__file__)); M = json.load(open(HERE + "/../data/marks.json")); WORDS = json.load(open(HERE + "/../data/words.json", encoding="utf-8")); word = lambda w, a=0.: next(x for x, y, s in WORDS if s.lower().startswith(w) and x >= a)
def ez(x, a=0., b=1.): x = min(max((x - a) / (b - a), 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
mix = lambda a, b, k: tuple(x + (y - x) * k for x, y in zip(a, b))
SUN = (150, 27)
PLACES = {"everest": dict(at=(27.95, 86.90), sun=SUN, levels=[(.32, 12, 13, 1500), (1.1, 10, 11, 1300), (4.2, 8, 9, 1100)], gain=1.5, sat=1.05),
          "plains": dict(at=(26.95, 86.95), sun=SUN, levels=[(.32, 12, 13, 1100), (1.3, 10, 11, 1300), (4.2, 8, 9, 1100)], gain=1.9, sat=1.15),
          "namtso": dict(at=(30.55, 90.75), sun=SUN, levels=[(.42, 12, 13, 1500), (1.2, 10, 11, 1200), (4.2, 8, 9, 1000)], gain=1.6, sat=1.1)}
A0, A1 = M["closed"] - .25, M["down"] - .08; B1 = M["ground"] - .10; C1 = word("and", M["ground"] + 1.5) - .1; D0, D1 = M["rough"] - .1, word("few", M["rough"]) - .45
DROP = word("pilots", M["down"]) - .15; FT = .3048
def altitude(t): return (38000 - 28000 * ez(t, DROP, DROP + 2.7)) * FT
def put(K, la, lo, h): P = GR.Place(*PLACES[K]["at"]); return [float(v) for v in P.xyz(la, lo, h)]
KMX, KMY = 1 / 98200., 1 / 111200.
def at(t):
    if t < A1:                                       # past Everest, seen from Nepal
        s = t - A0; k = ez(s, -1.5, A1 - A0 + 1.5); return dict(place="everest", pos=put("everest", 27.775, 86.80 + 240 * s * KMX, 38000 * FT), heading=90, pitch=2.2, roll=-1.5 + 1.2 * math.sin(s * .8), cam=mix((-52, -92, 17), (22, -100, 21), k), look=mix((2, 0, -6), (0, 0, -7), k), fov=42, shift=-.18)
    if t < B1:                                       # the drop, over the plains of Nepal
        s = t - A1; h = altitude(t); v = (altitude(t + .15) - altitude(t - .15)) / .3; p = -13.5 * min(abs(v) / 5600, 1); k = ez(t, A1, B1); u = ez(t, DROP - .2, DROP + 1.1) * (1 - ez(t, DROP + 1.9, DROP + 3.2)); return dict(place="plains", pos=put("plains", 26.72, 86.75 + 260 * s * KMX, h), heading=90, pitch=2 + p, roll=-3 * u, cam=mix(mix((58, -88, 14), (-46, -92, 20), k), (-30, -84, 34), u * .7), look=(0, 0, -5), fov=44, shift=-.16, cant=3 * u)
    if t < C1:                                       # the plateau: Namtso behind its wall of snow
        s = t - B1; k = ez(s, -.8, C1 - B1 + .8); return dict(place="namtso", pos=put("namtso", 30.29 + 170 * s * KMY * .70, 90.74 + 170 * s * KMX * .70, 8300 - 110 * s), heading=45, pitch=-1.5, roll=2.5 * math.sin(s * .9), cam=mix((-60, -86, 26), (-6, -98, 30), k), look=(0, 0, -9), fov=46, shift=-.17)
    s = t - D0; sh = lambda a, b: math.sin(s * a + b); b = 6.5 * sh(5.1, .3) + 4 * sh(9.3, 1.1) + 1.6 * sh(17, 2.); return dict(place="everest", pos=[a + b_ for a, b_ in zip(put("everest", 27.79 + 235 * s * KMY * .80, 87.10 - 235 * s * KMX * .6, 9300), (0, 0, .5 * b))], heading=323, pitch=2 + 1.4 * sh(6.3, .9) + .7 * sh(12, 0), roll=7 * sh(4.4, 0) + 3.5 * sh(10.1, 1.), cam=(-104 + 6 * s, 26 + 1.2 * sh(3, 0), 25 + 1.1 * sh(7.7, 1)), look=(10, 0, -6), fov=46, shift=-.16, cant=1.6 * sh(4.0, 2.))
if __name__ == "__main__": print("shots", [round(x, 2) for x in (A0, A1, B1, C1, D0, D1)], "drop", round(DROP, 2)); print(" ".join(f"{k / 30:.5f}" for a, b in ((A0, C1 + .35), (D0, D1 + .35)) for k in range(math.floor((a) * 30), math.ceil(b * 30))))
