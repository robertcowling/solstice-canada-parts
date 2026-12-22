"""'The US town with no sunrise gets more daylight than Miami': one real globe, one year of light. py film.py still 2 5 | chunk i n out.mp4"""
import os, sys, math, json, datetime as dt, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); NY = os.path.join(HERE, "../new-year-light"); sys.path.insert(0, NY); sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
import importlib.util as iu
_s = iu.spec_from_file_location("film", os.path.join(NY, "film.py")); N = iu.module_from_spec(_s); sys.modules["film"] = N; _s.loader.exec_module(N)
import film2 as M
from earth2 import earth
from film import Lay, F, fade, track, GL, IR, IB, INK, CREAM, PINK, SUN, smooth, A, W, H
V, END, DUR = .3, 44.3, 53.2; ez = lambda t, a, b: float(smooth(t, a, b)); PINKD = (214, 40, 108); J1 = dt.datetime(2026, 1, 1); JUN, DEC = dt.datetime(2026, 6, 21), dt.datetime(2026, 12, 21)
S = json.load(open(os.path.join(HERE, "series.json"))); CUM = {n: np.concatenate([[0], np.cumsum(S[n])]) for n in S}      # hours of daylight, day by day
UT, MI = (-156.79, 71.29), (-80.19, 25.76); FINE = (("alaska_z6", 640), ("useast_z6", 640)); CU, CM = (232, 985), (790, 1420)
WIDE = (-112., 51.5, 930.)
lon_, lat_, R_ = track([(0, -118), (3, -114), (9.0, -113), (12.4, -156.8), (15.2, -156.4)]), track([(0, 50.5), (3, 51.5), (9.0, 52), (12.4, 69.9), (15.2, 69.8)]), track([(0, 850), (2.4, 925), (9.0, 960), (12.4, 3300), (15.2, 3500)], True)
decclk = track([(0, 19.6), (9.2, 21.4), (15.5, 22.6)]); dec = track([(15.4, 13.6), (20.9, 27.5)]); jun = track([(20.7, 20.0), (30.9, 45.5)])
def total(t): return 365 * ez(t, 31.0, 35.4)
def view(t, sc):
    if sc == 0: return earth(t, lon_(t), lat_(t), R_(t), decclk(t), fine=FINE, day0=DEC)
    k = 1 + .0012 * (t - 15)
    if sc == 1: return earth(t, WIDE[0], WIDE[1], WIDE[2] * k, dec(t), fine=FINE, day0=DEC)
    if sc == 2: return earth(t, WIDE[0], WIDE[1], WIDE[2] * k, jun(t), fine=FINE, day0=JUN)
    if sc == 3: return earth(t, WIDE[0], WIDE[1], WIDE[2] * k, 19.6, fine=FINE, day0=J1 + dt.timedelta(days=float(min(364, total(t)))))
    return earth(t, WIDE[0] + (t - 38) * -1.6, WIDE[1] + (t - 38) * .8, WIDE[2] * k, 24.5 + (t - 38) * .55, fine=FINE, day0=JUN)
CUT = [(0, 0), (15.5, 1), (20.8, 2), (30.8, 3), (38.2, 4)]
def pill(im, xy, ll, c, name, big, al, col=INK, w=370, z=68):
    if al < .01: return
    x, y, _ = xy(*ll); L = Lay(); L.d.line([(x, y), c], fill=CREAM, width=4); L.pill((c[0] - w / 2, c[1] - 74, c[0] + w / 2, c[1] + 74), 28); L.text((c[0], c[1] - 40), name, IB, 36); L.text((c[0], c[1] + 24), big, GL, z, col); L.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=PINK, outline=CREAM, width=4); L.put(im, al)
TITLES = [(-1, 5.7, ["No sunrise until", "January 23"], 126), (5.95, 9.2, ["More daylight", "than Miami"], 134), (9.5, 15.3, ["Utqiagvik,", "Alaska"], 124), (15.7, 20.7, ["December:", "no sun at all"], 128), (21.0, 27.0, ["In summer it", "never sets"], 130), (27.2, 30.7, ["Miami still", "gets dark"], 130), (38.4, END + .3, ["That's daylight,", "not sunshine"], 124)]
CAPS = [(0, "This American town won't see the sun again"), (2.78, "until the twenty-third of January."), (5.6, "And it still gets more daylight than Miami."), (9.0, "This is Utqiagvik,"), (10.6, "at the very top of Alaska."), (13.25, "You might know it as Barrow."), (15.35, "In December, the sun never comes up."), (18.05, "Miami gets ten and a half hours."), (20.65, "But from the eleventh of May,"), (22.7, "the sun doesn't set."), (24.2, "Not once, until August."), (26.75, "Miami's longest day?"), (28.55, "Under fourteen hours."),
        (30.65, "Add up every day of 2026,"), (33.9, "and Alaska wins."), (35.0, "By a hundred and forty-nine hours."), (38.1, "That's daylight, mind you."), (40.2, "Not sunshine."), (41.55, "And definitely not warmth."), (43.9, None)]
def deco(im, xy, t, sc):
    if sc == 0:
        pill(im, xy, UT, CU, "Utqiagvik", "no sun", fade(t, 1.0, 5.8), PINKD); a = fade(t, 6.0, 9.2); k = 1 - (1 - min(1, max(0, (t - 6.0) / 1.0))) ** 3; pill(im, xy, UT, CU, "Utqiagvik, 2026", f"{int(4586 * k):,} h", a, PINKD, 390); pill(im, xy, MI, CM, "Miami, 2026", f"{int(4437 * k):,} h", a, INK, 390)
        a = ez(t, 11.6, 12.2)
        if a > 0: x, y, _ = xy(*UT); L = Lay(); L.pill((x - 175, y + 40, x + 175, y + 160), 26); L.text((x, y + 78), "Utqiagvik", IB, 42); L.text((x, y + 126), "71\u00b0 north", IR, 34); L.d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=PINK, outline=CREAM, width=4); L.put(im, a)
    elif sc == 1:
        pill(im, xy, UT, CU, "Utqiagvik", "0 hours", ez(t, 16.0, 16.4), INK); pill(im, xy, MI, CM, "Miami", "10h 32m", ez(t, 18.3, 18.7), PINKD); L = Lay(); L.text((540, 510), "December 21, one turn of the Earth", IB, 38); L.put(im, 1)
    elif sc == 2:
        pill(im, xy, UT, CU, "Utqiagvik", "24 hours", ez(t, 22.9, 23.3), PINKD); pill(im, xy, MI, CM, "Miami", "13h 45m", ez(t, 28.4, 28.8), INK); L = Lay(); L.text((540, 510), "June 21, one turn of the Earth", IB, 38); L.put(im, 1)
    elif sc == 3:
        d = total(t); i = int(d); g = lambda n: CUM[n][i] + (d - i) * S[n][min(364, i)]; pill(im, xy, UT, CU, "Utqiagvik", f"{round(g('Utqiagvik')):,} h", 1, PINKD if t > 34 else INK); pill(im, xy, MI, CM, "Miami", f"{round(g('Miami')):,} h", 1)
        a = 1 - ez(t, 35.0, 35.3); L = Lay(); D = J1 + dt.timedelta(days=min(364, i)); L.text((540, 300), "Every day of 2026", GL, 112); L.text((540, 420), f"{D:%B} {D.day}", IB, 54); L.put(im, a); k = 1 - (1 - min(1, max(0, (t - 35.3) / .7))) ** 3
        if k > 0: z = int(188 * (.8 + .2 * k)); s = f"{round(149 * k)} hours"; ws, wp = F(GL, z).getlength(s), F(IB, int(z * .8)).getlength("+"); x0 = 540 - (ws + wp + 10) / 2; L = Lay(); L.text((x0, 322), "+", IB, int(z * .8), PINKD, a="lm"); L.text((x0 + wp + 10, 312), s, GL, z, a="lm"); L.text((540, 445), "more for Alaska: over six whole days", IB, 42); L.put(im, min(1, k * 2))
    return im
def scene(t, sc): im, xy = view(t, sc); return deco(im, xy, t, sc)
_pi = os.path.join(HERE, "print", "utqiagvik-framed.png")
if os.path.exists(_pi): N.printim = lambda: (lambda im: im.crop(im.getbbox()))(Image.open(_pi).convert("RGBA"))
def frame(t):
    if t > END + .95: im = N.cached("cta", N.ctabg).copy()
    else:
        k = max(i for i, c in enumerate(CUT) if c[0] <= t); im = scene(t, CUT[k][1]); u = (t - CUT[k][0]) / .5
        if k and u < 1: im = Image.blend(scene(t, CUT[k - 1][1]), im, float(smooth(u, 0, 1)))
    for a_, b_, rows, z in TITLES:
        al = fade(t, a_, b_, .35, .25)
        if al > 0:
            L = Lay()
            for i, s in enumerate(rows): L.text((540, 288 + i * z * (1.1 if rows[0][0] == 'U' else .96)), s, GL, z)
            L.put(im, al)
    N.cta(im, t + 55.7 - END); L = Lay(); L.text((540, 190), "warmsector.com", IB, 30); L.put(im, 1 - ez(t, END, END + .5)); M.caps(im, t, CAPS, V); return np.asarray(im.convert("RGB"))
if __name__ == "__main__": M.main(frame, HERE, END, DUR)
