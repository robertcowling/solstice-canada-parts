"""jet.py: a plain modern twin jet, built from sections (metres; nose +x, left wing +y, up +z). No airline, no maker."""
import math, numpy as np, cv2
L, RAD = 57., 2.88
def body(ns=150, na=72):
    s = np.concatenate([np.linspace(0, 1, 46) ** 1.9 * 9, np.linspace(9, 38, 40)[1:], np.linspace(38, L, 66)[1:]]); a = np.linspace(0, 2 * np.pi, na + 1); u = np.clip(s / 8.6, 0, 1); r = RAD * (1 - (1 - u) ** 2.15) ** .62; dz = -.95 * (1 - u) ** 2.3; w = np.clip((s - 37) / 20, 0, 1); r = r * (1 - .90 * w ** 1.65); dz = dz + 2.05 * w ** 1.5
    X = L * .46 - s[:, None] + 0 * a; Y = r[:, None] * np.sin(a) * (1 - .0 * a); Z = dz[:, None] + 1.05 * r[:, None] * np.cos(a); return grid(X, Y, Z, np.stack(np.broadcast_arrays((s / L)[:, None], (a / (2 * np.pi))[None]), -1))
def grid(X, Y, Z, uv=None):
    n, m = X.shape; v = np.stack([X, Y, Z], -1).reshape(-1, 3); I = np.arange(n * m).reshape(n, m); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); return v, q, (np.zeros((n * m, 2)) if uv is None else np.asarray(uv).reshape(-1, 2))
def foil(n=26):
    c = (1 - np.cos(np.linspace(0, np.pi, n))) / 2; t = 5 * (.2969 * np.sqrt(c) - .126 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4); cam = .10 * c * (1 - c) ** 2 * .9; return np.r_[c[::-1], c[1:]], np.r_[t[::-1], -t[1:]], np.r_[cam[::-1], cam[1:]]
def wing(sec, up="z"):
    """sec: rows of (span, leading edge x, height, chord, thickness)"""
    sec = np.array(sec, float); k = np.linspace(0, 1, 60); g = np.linspace(0, 1, len(sec)); from_ = [np.interp(k, g, sec[:, i]) for i in range(5)]; sp, le, ht, ch, th = from_; c, t, m = foil(); X = le[:, None] - c * ch[:, None]; T = (t * th[:, None] + m) * ch[:, None]; A = np.broadcast_to(sp[:, None], X.shape); u = np.stack(np.broadcast_arrays(k[:, None], c[None]), -1)
    if up == "z": return grid(X, A, ht[:, None] + T, u)
    return grid(X, T, A, u)
def lathe(x, r, na=56, at=(0, 0, 0)): a = np.linspace(0, 2 * np.pi, na + 1); x, r = np.array(x, float), np.array(r, float); return grid(at[0] + x[:, None] + 0 * a, at[1] + r[:, None] * np.sin(a), at[2] + r[:, None] * np.cos(a), np.stack(np.broadcast_arrays(np.linspace(0, 1, len(x))[:, None], (a / 2 / np.pi)[None]), -1))
mir = lambda p: (p[0] * (1, -1, 1), p[1][:, ::-1], p[2])
def parts():
    """name -> (vertices, quads, uv, material)"""
    o = {"body": (*body(), "skin")}
    w = [(1.6, 7.2, -1.55, 12.6, .125), (4.5, 5.2, -1.30, 10.4, .118), (9.6, 1.75, -.80, 7.6, .108), (17, -3.1, .15, 5.4, .10), (24, -7.7, 1.45, 3.6, .095), (28.2, -10.6, 2.5, 2.35, .09), (30.0, -12.6, 3.15, 1.35, .085), (30.6, -14.0, 3.45, .5, .08)]; W = wing(w); o["wingL"] = (*W, "metal"); o["wingR"] = (*mir(W), "metal")
    h = [(.5, -22.0, 1.75, 5.4, .10), (5, -24.9, 2.2, 3.7, .09), (9.8, -28.2, 2.7, 1.8, .085)]; h = wing(h); o["tailL"] = (*h, "metal"); o["tailR"] = (*mir(h), "metal")
    o["fin"] = (*wing([(1.8, -16.6, 0, 9.6, .10), (4.2, -19.6, 0, 7.2, .10), (10.9, -25.6, 0, 3.0, .09), (11.4, -26.3, 0, 2.2, .06)], "y"), "fin")
    for s, n in ((1, "L"), (-1, "R")):
        c = (6.6, s * 9.4, -3.35); o["nac" + n] = (*lathe([1.15, .55, .12, .0, .10, .35, .9, 1.9, 3.4, 4.9, 5.4, 5.36, 4.4], [1.30, 1.34, 1.42, 1.53, 1.64, 1.73, 1.83, 1.90, 1.84, 1.55, 1.42, 1.36, 1.30], at=(c[0], c[1], c[2])), "nac"); v, q, u = o["nac" + n][:3]; v = v.copy(); v[:, 0] = 2 * c[0] - v[:, 0]; o["nac" + n] = (v, q[:, ::-1], u, "nac")
        def flip(p, m): v = p[0].copy(); v[:, 0] = 2 * c[0] - v[:, 0]; return (v, p[1][:, ::-1], p[2], m)
        o["fan" + n] = flip(lathe([1.1, 1.1], [.0001, 1.34], at=c), "fan"); o["spin" + n] = flip(lathe([.55, .62, .8, 1.1], [.001, .14, .28, .42], at=c), "nac"); o["core" + n] = flip(lathe([4.0, 5.6, 6.3, 6.3, 7.3], [1.0, .82, .62, .40, .02], at=c), "hot")
        y = c[1]; X = np.array([[c[0] - 1.1, c[0] - 8.6], [c[0] - .8, c[0] - 9.0]]); P = [np.array([[X[0, 0], y + e, c[2] + 1.7], [X[0, 1], y + e, c[2] + 1.35], [X[0, 1] + .2, y + e, -.85], [X[0, 0] - 2.9, y + e, -.62]]) for e in (-.2, .2)]; o["pyl" + n] = (np.concatenate(P), np.array([[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [2, 6, 7, 3], [3, 7, 4, 0]]), np.zeros((8, 2)), "nac")
    o["fair"] = (*lathe(np.linspace(-6.5, 10.5, 40), 2.3 * np.sqrt(np.clip(1 - ((np.linspace(-6.5, 10.5, 40) - 2) / 8.55) ** 2, 0, 1)) + .001, at=(-2.2, 0, -1.28)), "skin2"); return o
def skin(W=8192, H=2048):
    """the body's paint: along = nose to tail, down = round from the top. White over pale grey, rows of windows, doors, flight deck glass."""
    im = np.full((H, W, 3), (244, 243, 240), np.uint8); X = lambda s: int(s / L * W); V = lambda d: int(d / 360 * H)
    for lo, hi in ((112, 248),): im[V(lo):V(hi)] = (196, 200, 206)
    for d0, d1, sg in ((78, 82.5, 1), (277.5, 282, -1)):
        for i, s in enumerate(np.arange(8.4, 45.5, .56)):
            if any(abs(s - q) < .75 for q in (8.0, 20.3, 33.2, 45.6)): continue
            cv2.rectangle(im, (X(s), V(d0)), (X(s + .27), V(d1 + 1.8)), (30, 34, 42), -1); cv2.rectangle(im, (X(s) - 2, V(d0) - 2), (X(s + .27) + 2, V(d1 + 1.8) + 2), (205, 206, 206), 2)
        for s in (7.6, 20.0, 32.9, 45.2): a, b = (V(70), V(108)) if sg > 0 else (V(252), V(290)); cv2.rectangle(im, (X(s), a), (X(s + 1.05), b), (150, 152, 156), 4)
    for sg in (1, -1):
        for a0, a1, s0, s1, k in ((5, 27, 2.35, 3.55, .30), (29, 50, 2.55, 3.95, .55), (52, 68, 3.05, 4.55, .55)):
            q = [(s0, a0), (s0 + k * .35, a1), (s1 + k * .5, a1), (s1, a0)]; q = np.array([(X(s), V(a if sg > 0 else 360 - a)) for s, a in q]); cv2.fillPoly(im, [q], (16, 19, 26), cv2.LINE_AA); cv2.polylines(im, [q], True, (120, 122, 126), 5, cv2.LINE_AA)
    for s in np.arange(6, 54, 5.2): cv2.line(im, (X(s), 0), (X(s), H), (226, 226, 224), 2)
    return im
