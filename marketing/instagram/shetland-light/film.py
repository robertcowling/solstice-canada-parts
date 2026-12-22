"""'Shetland got more daylight than Cornwall': a 3D UK under the real sun. py film.py still 2 5 | chunk i n out.mp4"""
import os, sys, math, json, datetime as dt, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); NY = os.path.join(HERE, "../new-year-light"); sys.path.insert(0, NY)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
import importlib.util as iu
_s = iu.spec_from_file_location("film", os.path.join(NY, "film.py")); N = iu.module_from_spec(_s); sys.modules["film"] = N; _s.loader.exec_module(N)
import film2 as M
from earth2 import earth
from film import Lay, F, fade, track, GL, IR, IB, INK, CREAM, PINK, SUN, smooth
V, END, DUR = .4, 43.6, 52.0; S = json.load(open(os.path.join(HERE, "series.json"))); J1 = dt.datetime(2026, 1, 1); ez = lambda t, a, b: float(smooth(t, a, b))
DL = {n: np.array([round(z) - round(a) for a, z in zip(*S[n])]) for n in S}; T0 = dict(Lerwick=4521.6, Penzance=4476.0); CUM = {n: np.concatenate([[0], np.cumsum(DL[n])]) / DL[n].sum() * T0[n] for n in DL}   # daily minutes, scaled to the unrounded year total
LK, PZ = (-1.145, 60.155), (-5.537, 50.118); JUN, DEC = dt.datetime(2026, 6, 21), dt.datetime(2026, 12, 21); FINE = (("uk_z7", 700), ("shet_z9", 7000)); PINKD = (214, 40, 108)
hm = lambda m: f"{int(m) // 60}h {int(m) % 60:02d}m"
clk = lambda h: f"{(int(h) - 1) % 12 + 1}:{int(h % 1 * 60 + 1e-6) // 5 * 5:02d}{'am' if h % 24 < 12 else 'pm'}"
lon_, lat_, R_ = track([(0, -3.9), (4.9, -3.7), (7.2, -1.25), (9.6, -1.2)]), track([(0, 55.0), (4.9, 55.2), (7.2, 60.32), (9.6, 60.36)]), track([(0, 3900), (4.9, 4350), (7.2, 21000), (9.6, 22500)], True)
def total(t): return 365 * ez(t, 23.0, 27.6)
def view(t, sc):
    if sc == 0: return earth(t, lon_(t), lat_(t), R_(t), 20.45 + t * .045, fine=FINE, day0=JUN)
    if sc == 1: return earth(t, -3.6, 55.2, 4250 + 12 * t, dusk(t), fine=FINE, day0=DEC)
    if sc == 2: return earth(t, -3.6, 55.2, 4250 + 12 * (t - 7), dawn(t) - 1, fine=FINE, day0=JUN)
    if sc == 3: return earth(t, -3.6, 55.2, 4250, 12.2, fine=FINE, day0=J1 + dt.timedelta(days=int(min(364, total(t)))))
    if sc == 5: im, xy = earth(t, -3.6, 55.2, 4250 + 14 * (t - 39), 11.5 + (t - 39) * .1, fine=FINE, day0=JUN); return clouds(im, t), xy
    return sunset(t), None
def cloudfield():
    rng = np.random.default_rng(12); n = 2048; fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"); k = np.hypot(fx * .8, fy * 1.25); k[0, 0] = 1
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.where(k > 1.6 / n, k ** -2.05, 0)).real; f = (f - f.mean()) / f.std(); return f.astype(np.float32)
def clouds(im, t):
    """Atlantic cloud rolling in from the west, with its shadow on the ground."""
    import cv2
    f = N.cached("cloud", cloudfield); W, H = 1080, 1920; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); u = t - 39.4
    def cov(dx, dy):
        a = cv2.remap(f, np.mod((X + dx) * .62 - u * 40, 2048), np.mod((Y + dy) * .62 + u * 12, 2048), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP); front = smooth(-(X + .35 * Y - 700), -(u * 560 - 500) - 200, -(u * 560 - 500) + 500); return smooth(a + 2.1 * front, 1.0, 2.7) * front
    c, s = cov(0, 0), cov(-26, -34); g = cv2.GaussianBlur(c, (0, 0), 9); gy, gx = np.gradient(g); lit = np.clip(.86 - (gx + gy) * 11, .55, 1.04)[..., None]
    a = np.asarray(im.convert("RGB"), np.float32); top = (1 - smooth(-Y, -730, -430))[..., None]; a = a * (1 - (.20 * cv2.GaussianBlur(s, (0, 0), 16) * (1 - c))[..., None] * top * N.A(1, 1.15, .8)); col = N.A(255, 246, 244) * lit + N.A(206, 176, 222) * (1 - lit) * .9; m = (c * .95)[..., None] * top
    return Image.fromarray(np.clip(a * (1 - m) + col * m, 0, 255).astype(np.uint8)).convert("RGBA")
dusk = track([(9.2, 14.2), (12.6, 15.45), (16.6, 16.0)]); dawn = track([(16.2, 20.7), (19.4, 21.85), (23.2, 22.2)])     # GMT in December, BST in June
CUT = [(0, 0), (9.25, 1), (16.15, 2), (22.95, 3), (30.0, 4), (39.4, 5), (99, 5)]
def pill(im, xy, ll, c, name, big, al, col=INK, w=350):
    if al < .01: return
    x, y, _ = xy(*ll); L = Lay(); L.d.line([(x, y), c], fill=CREAM, width=4); L.pill((c[0] - w / 2, c[1] - 74, c[0] + w / 2, c[1] + 74), 28); L.text((c[0], c[1] - 40), name, IB, 36); L.text((c[0], c[1] + 24), big, GL, 68, col)
    L.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=PINK, outline=CREAM, width=4); L.put(im, al)
CL, CP = (838, 690), (232, 1230)
def sunset(t):
    """Two suns set at the same speed: the path is flatter at Lerwick (90 minus latitude), so the sun takes longer to go."""
    W, H = 1080, 1920; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); hz = 1120.; r = 72.; q = np.clip((Y - 520) / (hz - 520), 0, 1)[..., None]
    A = N.A; img = A(254, 216, 226) * (1 - q) + A(255, 206, 158) * q; u = max(0., t - 31.6) * 94; sy = []
    for cx0, la in ((60, 50.118), (590, 60.155)):
        a = math.radians(90 - la); h0 = 250.; s = min(u, (h0 + r) / math.sin(a)); x0 = cx0 + (0 if la < 55 else -10) + 40; x, y = x0 + s * math.cos(a), hz - h0 + s * math.sin(a); sy.append((x0, hz - h0, x, y, a, s >= (h0 + r) / math.sin(a) - 9))
        d = np.hypot(X - x, Y - y); half = np.clip((X - 540 if la > 55 else 540 - X) + .5, 0, 1); up = np.clip(hz - Y + .5, 0, 1) * half; vis = np.clip((hz + r - y) / (2 * r), 0, 1)
        g = (np.exp(-np.clip(d - r, 0, None) / 120) * up * .85 * vis)[..., None]; img = img * (1 - g) + A(255, 236, 170) * g; k = (np.clip(r - d + .5, 0, 1) * up)[..., None]; v = np.clip((Y - y + r) / (2 * r), 0, 1)[..., None]; img = img * (1 - k) + (A(255, 206, 84) * (1 - v) + A(255, 104, 128) * v) * k
        dep = np.clip(Y - hz, 0, None); wv = np.sin(dep * .30 + 5 * np.sqrt(dep) - t * 2.6 + 1.1 * np.sin(X * .019 + t * .9 + dep * .05)); sea = np.clip(Y - hz + .5, 0, 1) * half; b = np.clip(dep / 700, 0, 1)[..., None]; col = A(150, 122, 206) * (1 - b) + A(62, 74, 168) * b
        ref = np.exp(-((X - x) / (62 + dep * .26 + 26 * wv)) ** 2) * (wv > -.2) * np.clip(1 - dep / 760, 0, 1) * vis; col = col + (.10 * wv * np.clip(1 - dep / 800, 0, 1))[..., None] * A(120, 100, 90); ref = ref[..., None] * .85; col = col * (1 - ref) + A(255, 190, 140) * ref; img = img * (1 - sea[..., None]) + col * sea[..., None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA"); L = Lay()
    for (x0, y0, x, y, a, dn), nm in zip(sy, ("Penzance", "Lerwick")):
        xe, ye = x0 + (hz - y0) / math.tan(a), hz
        for f in np.arange(0, 1, .075): L.d.line([(x0 + (xe - x0) * f, y0 + (ye - y0) * f), (x0 + (xe - x0) * (f + .035), y0 + (ye - y0) * (f + .035))], fill=INK + (120,), width=4)
        c = 270 if nm == "Penzance" else 810; L.pill((c - 165, 1212, c + 165, 1352), 26); L.text((c, 1250), nm, IB, 38); L.text((c, 1312), "sun has set" if dn else "still up", GL, 48, INK if dn else PINKD)
    L.d.line([(540, 560), (540, 1920)], fill=CREAM, width=6); L.put(im, 1); return im
TITLES = [(-1, 4.6, ["Shetland got", "more daylight", "than Cornwall"], 104), (5.0, 9.4, ["Yes, Shetland,", "in Scotland"], 128), (9.7, 16.2, ["In midwinter,", "Cornwall wins"], 124), (16.5, 23.0, ["In midsummer,", "Shetland wins"], 124), (30.2, 39.4, ["In Shetland, the", "sun sets slowly"], 118), (39.7, END + .3, ["That's daylight,", "not sunshine"], 124)]
CAPS = [(0, "Shetland got more daylight than Cornwall this year."), (4.4, "Yes, Shetland."), (6.4, "The most northerly islands in Scotland."), (9.1, "In midwinter, you'd never believe it."), (11.5, "Lerwick gets under six hours of daylight."), (14.4, "Penzance gets eight."), (15.95, "But by midsummer,"), (18.05, "Lerwick has nearly nineteen."), (20.45, "Penzance, just over sixteen."),
        (22.75, "Add up every day of 2026,"), (25.85, "and Lerwick wins."), (27.4, "By forty-six hours."), (29.75, "Why?"), (30.85, "That far north, the sun rises and sets at a slant."), (34.7, "So it lingers on the horizon,"), (36.7, "and the days gain a few extra minutes."), (39.3, "That's daylight, mind you."), (41.2, "Not sunshine."), (43.2, None)]
def deco(im, xy, t, sc):
    if sc == 0:
        a = 1 - ez(t, 4.6, 5.0); k = .4 + .6 * (1 - (1 - min(1, t / 1.2)) ** 3); pill(im, xy, LK, CL, "Shetland", f"{int(4522 * k):,} h", a, PINKD); pill(im, xy, PZ, CP, "Cornwall", f"{int(4476 * k):,} h", a)
        a = ez(t, 6.9, 7.4)
        if a > 0: x, y, _ = xy(*LK); L = Lay(); L.pill((x + 60, y - 34, x + 270, y + 34), 24); L.text((x + 165, y), "Lerwick", IB, 40); L.d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=PINK, outline=CREAM, width=4); L.put(im, a)
    elif sc in (1, 2):
        i = 354 if sc == 1 else 171; ta, tb = (11.7, 14.6) if sc == 1 else (18.3, 20.7); pill(im, xy, LK, CL, "Lerwick", hm(DL["Lerwick"][i]), ez(t, ta, ta + .4), PINKD if sc == 2 else INK); pill(im, xy, PZ, CP, "Penzance", hm(DL["Penzance"][i]), ez(t, tb, tb + .4), PINKD if sc == 1 else INK)
        L = Lay(); s = f"21 December, {clk(dusk(t))} (GMT)" if sc == 1 else f"21 June, {clk(dawn(t))} (BST)"; L.text((540, 510), s, IB, 40); L.put(im, 1)
    elif sc == 3:
        d = total(t); i = int(d); g = lambda n: CUM[n][i] + (d - i) * (DL[n][min(364, i)] / 60); pill(im, xy, LK, CL, "Lerwick", f"{round(g('Lerwick')):,} h", ez(t, 23.0, 23.4), PINKD if t > 26 else INK); pill(im, xy, PZ, CP, "Penzance", f"{round(g('Penzance')):,} h", ez(t, 23.0, 23.4))
        a = 1 - ez(t, 27.4, 27.7); L = Lay(); D = J1 + dt.timedelta(days=min(364, i)); L.text((540, 300), "Every day of 2026", GL, 112); L.text((540, 420), f"{D.day} {D:%B}", IB, 54); L.put(im, a)
        k = 1 - (1 - min(1, max(0, (t - 27.6) / .6))) ** 3
        if k > 0: z = int(210 * (.8 + .2 * k)); s = f"{round(46 * k)} hours"; ws, wp = F(GL, z).getlength(s), F(IB, int(z * .8)).getlength("+"); x0 = 540 - (ws + wp + 10) / 2; L = Lay(); L.text((x0, 330), "+", IB, int(z * .8), PINKD, a="lm"); L.text((x0 + wp + 10, 320), s, GL, z, a="lm"); L.text((540, 455), "more for Lerwick", IB, 46); L.put(im, min(1, k * 2))
    return im
def scene(t, sc): im, xy = view(t, sc); return deco(im, xy, t, sc) if xy else im
def frame(t):
    if t > END + .95: im = N.cached("cta", N.ctabg).copy()
    else:
        k = max(i for i, c in enumerate(CUT) if c[0] <= t); im = scene(t, CUT[k][1]); u = (t - CUT[k][0]) / .5
        if k and u < 1: im = Image.blend(scene(t, CUT[k - 1][1]), im, float(smooth(u, 0, 1)))
    for a_, b_, rows, z in TITLES:
        al = fade(t, a_, b_, .4, .3)
        if al > 0:
            L = Lay()
            for i, s in enumerate(rows): L.text((540, 296 + i * z * .98 - (30 if len(rows) == 3 else 0)), s, GL, z)
            L.put(im, al)
    N.cta(im, t + 55.7 - END); L = Lay(); L.text((540, 190), "warmsector.com", IB, 30); L.put(im, 1 - ez(t, END, END + .5)); M.caps(im, t, CAPS, V); return np.asarray(im.convert("RGB"))
if __name__ == "__main__": M.main(frame, HERE, END, DUR)
