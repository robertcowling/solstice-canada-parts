"""post.py: puts the air, the sky and the grade on an air.py frame. picture(npz) -> float RGB 0..255, before words. py post.py OUT.jpg A.npz B.npz .."""
import json, math, sys, cv2, numpy as np
EXP = .62; f = np.float32; A = lambda *v: np.array(v, f)
HAZE = {"everest": .012, "plains": .055, "namtso": .010, "makalu": .012}
def sm(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def picture(p):
    z = np.load(p); g, d, j = (z[k].astype(f) for k in "gdj"); m = json.loads(str(z["meta"])); H, W = g.shape[:2]; Q = z["cam"]; R = Q[:3, :3]; fo = .5 / math.tan(math.radians(m["fov"]) / 2)
    X, Y = np.meshgrid((np.arange(W) + .5) / W - .5, (H / 2 - np.arange(H) - .5) / W); r = np.stack([X, Y + m["shift"], -np.full_like(X, fo)], -1); r /= np.linalg.norm(r, axis=-1, keepdims=True); r = (r @ R.T).astype(f); s = A(*m["sun"]); el = np.degrees(np.arcsin(np.clip(r[..., 2], -1, 1))); cz = m["camz"] / 1000; dip = -math.degrees(math.acos(6371 / (6371 + max(cz, .1)))); e = el - dip; mu = (r * s).sum(-1)
    hor = A(.62, .70, .82); up = A(.045, .115, .33); mid = A(.20, .36, .66); k1, k2 = np.exp(-np.maximum(e, 0) / 3.2)[..., None], np.exp(-np.maximum(e, 0) / 15)[..., None]; sky = up * (1 - k2) + mid * (k2 - k1 * .9) + hor * k1; sky += A(1., .60, .30) * (np.exp(-np.maximum(e, 0) / 4.) * (.26 + .30 * np.clip(mu, 0, 1) ** 3))[..., None]
    a = np.clip(g[..., 3:], 0, 1); da = d[..., 2:]; aa = np.maximum(da, 1e-3); ok = da > .3; D = np.where(ok, d[..., :1] / aa, 380.); hs = np.where(ok, d[..., 1:2] / aa - 100, 4. - 380. ** 2 / 12742) + D * D / (2 * 6371); hs = np.clip(hs, 0, 9)
    def tau(b, h): u = hs - cz; n = np.abs(u) < .04; v = np.where(n, 1., u); return b * D * np.where(n, np.exp(-(hs + cz) / 2 / h), h * (math.exp(-cz / h) - np.exp(-hs / h)) / v)      # level with the camera: no dividing by nearly nothing
    t = tau(A(.0058, .0135, .0290) * 1.0, 8.) + tau(HAZE[m["place"]], 1.5); tr = np.exp(-t); air = hor * A(.80, .92, 1.08) * .80 + A(1., .62, .34) * (.16 + .16 * np.clip(mu, 0, 1) ** 2)[..., None]; land = g[..., :3] / np.maximum(g[..., 3:], 1e-3); land = land * tr + air * (1 - tr); im = sky * (1 - a) + land * a
    im = im * (1 - np.clip(j[..., 3:], 0, 1)) + j[..., :3] * 1.02; im = np.maximum(im, 0) * EXP
    b = np.maximum(im - .9, 0); im += cv2.GaussianBlur(b, (0, 0), W / 110) * .45; q = im * .92; im = (q * (2.51 * q + .03)) / (q * (2.43 * q + .59) + .14); l = im.mean(-1, keepdims=True); im = l + (im - l) * 1.10
    return np.clip(im, 0, 1) ** (1 / 2.2) * 255
if __name__ == "__main__" and sys.argv[1] == "--plates":
    import os; os.makedirs(sys.argv[2], exist_ok=True)
    for p in sys.argv[3:]: assert cv2.imwrite(f"{sys.argv[2]}/{os.path.basename(p)[:-4]}.jpg", np.round(picture(p)[..., ::-1]).astype(np.uint8), [1, 97])
elif __name__ == "__main__":
    L = [cv2.resize(picture(p), (540, 960), interpolation=cv2.INTER_AREA) for p in sys.argv[2:]]; n = 5; L += [L[0] * 0] * (-len(L) % n if len(L) > n else 0); cv2.imwrite(sys.argv[1], np.vstack([np.hstack(L[i:i + n]) for i in range(0, len(L), n)])[..., ::-1], [1, 92])
