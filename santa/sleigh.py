"""sleigh.py: Santa, his sleigh and three reindeer, drawn from strokes, flying left. sprite() -> premultiplied RGBA float, about 1100 wide; anchor is Santa."""
from functools import lru_cache
import cv2, numpy as np
Q = 4
def cap(m, pts, ws):
    for (a, b), (w0, w1) in zip(zip(pts, pts[1:]), zip(ws, ws[1:])):
        for u in np.linspace(0, 1, 40): x, y, r = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, w0 + (w1 - w0) * u; cv2.circle(m, (int(x * 16 * Q), int(y * 16 * Q)), max(int(r * 16 * Q), 8), 255, -1, cv2.LINE_AA, 4)
def curve(p, n=24):
    p = np.array(p, float); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); o = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, n, endpoint=False): a, b, c, d = p[i - 1:i + 3]; o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(o + [p[-2]])
def poly(m, p, v=255): cv2.fillPoly(m, [np.round(curve(p) * 16 * Q).astype(np.int32)], v, cv2.LINE_AA, 4)
def deer(m, ox, oy, s, k):
    P = lambda *q: [(ox + a * s, oy + b * s) for a, b in q]; R = lambda *q: [a * s for a in q]
    cap(m, P((-22, -1), (-4, 1), (12, -3), (24, -4)), R(11.5, 9.6, 8.6, 9.6)); cap(m, P((-24, -5), (-33, -18), (-39, -29)), R(9, 6, 4.6)); cap(m, P((-39, -29), (-46, -27), (-54, -23)), R(5, 3.9, 2.4)); cap(m, P((-36, -32), (-29, -36)), R(2, .8)); cap(m, P((32, -7), (38, -12)), R(3, 1.2))
    for q, w in ((curve([(-38, -33), (-36, -43), (-28, -51), (-27, -60)]), 1.5), (curve([(-36, -43), (-42, -50), (-42, -57)]), 1.2), (curve([(-29, -50), (-20, -54), (-17, -61)]), 1.2), (curve([(-33, -47), (-35, -55)]), 1.)): cap(m, P(*q[::6], q[-1]), R(*np.linspace(w, w * .6, len(q[::6]) + 1)))
    a, b = (0, 0) if k % 2 == 0 else (4, 5)
    cap(m, P((-24, 5), (-41, 9 + a), (-47 - b, 19)), R(5, 2.6, 1.7)); cap(m, P((-19, 7), (-31, 18 + b), (-43, 21 + b)), R(5, 2.5, 1.7)); cap(m, P((23, 0), (31, 11), (42, 12 + a), (53, 21)), R(8, 4.2, 2.4, 1.7)); cap(m, P((20, 1), (26, 14), (36, 19 + b), (45, 29)), R(7, 3.8, 2.3, 1.7))
@lru_cache(None)
def sprite():
    w, h = 1120, 330; m = np.zeros((h * Q, w * Q), np.uint8); red = np.zeros_like(m)
    for k, (x, y) in enumerate(((120, 118), (330, 140), (540, 162))): deer(m, x, y, 1.72, k)
    cap(m, [tuple(q) for q in curve([(75, 100), (290, 134), (500, 158), (700, 186), (800, 176)])[::4]], [2] * 100)
    poly(m, [(742, 128), (728, 158), (742, 196), (776, 222), (852, 230), (930, 226), (976, 200), (992, 150), (1000, 96), (984, 92), (962, 128), (930, 146), (870, 160), (800, 164), (764, 146)]); cap(m, [tuple(q) for q in curve([(742, 214), (708, 226), (690, 246), (706, 264), (760, 268), (880, 268), (1010, 264)])[::3]], [4.2] * 100)
    for x in (790, 880, 960): cap(m, [(x, 222), (x - 4, 266)], [3.6, 3.6])
    poly(m, [(900, 150), (884, 112), (900, 72), (944, 52), (986, 72), (1002, 116), (984, 156), (940, 164)]); cap(m, [(940, 54), (950, 38)], [9, 5])
    cap(m, [(836, 156), (838, 120), (840, 100)], [31, 27, 18]); cap(m, [(828, 112), (800, 130), (784, 140)], [10, 8, 7]); cap(m, [(836, 78)] * 2, [17, 17]); cap(m, [(820, 92), (816, 106)], [12, 7]); cap(m, [(838, 66), (850, 50), (872, 52)], [15, 9, 4]); cap(m, [(880, 56)] * 2, [6, 6]); cv2.circle(red, (int(27.5 * Q), int(80 * Q)), int(6.5 * Q), 255, -1, cv2.LINE_AA)
    d = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; return d(m), d(red)
ANCH = (840., 150.)
def draw(im, x, y, width, ang, a=1., t=0., spr=None):
    """Santa himself sits at x, y; ang: degrees he tips by."""
    m, red = sprite(); s = width / m.shape[1]; H, W = im.shape[:2]; mm, rr = (cv2.GaussianBlur(q, (0, 0), max(.36 / s, .3)) if s < .8 else q for q in (m, red)); M = cv2.getRotationMatrix2D(ANCH, -ang, s); M[:, 2] += np.array((x, y)) - ANCH; g = lambda q: cv2.warpAffine(q, M, (W, H), flags=cv2.INTER_LINEAR) * a; k, r = g(mm)[..., None], g(rr)[..., None]
    sh = cv2.GaussianBlur(k, (0, 0), 9)[..., None]; im *= 1 - np.clip(sh * .8, 0, .55); gl = cv2.GaussianBlur(k, (0, 0), 20)[..., None]; im += gl * np.array((255, 190, 96), np.float32) * .62; im *= 1 - k; im += k * np.array((255, 243, 214), np.float32); rg = cv2.GaussianBlur(r, (0, 0), 9)[..., None]; im += rg * np.array((255, 40, 30), np.float32) * 5 * (.8 + .2 * np.sin(t * 6)); r = np.clip(r * 1.3, 0, 1); im *= 1 - r; im += r * np.array((255, 58, 44), np.float32)
if __name__ == "__main__":
    im = np.zeros((420, 1180, 3), np.float32) + np.array((24, 34, 74), np.float32); draw(im, 860, 200, 1100, 0); b = np.zeros((420, 500, 3), np.float32) + np.array((24, 34, 74), np.float32); draw(b, 340, 200, 330, 12); cv2.imwrite("work/sleigh.png", np.clip(np.hstack([im, b]), 0, 255)[..., ::-1])
