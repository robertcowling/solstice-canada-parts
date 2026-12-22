"""one.py name la lo head tilt dist cy hour sec scale: one still at true speed."""
import sys, storm as S, lights as L, cv2
cv2.setNumThreads(4); a = sys.argv; la, lo, hd, ti, di, cy, h, s, sc = map(float, a[2:11]); im = S.render(S.look(la, lo, hd, ti, di, cy=cy), h + s / 3600, 1., L.real(s, h), L.farlapse(h) if di > .1 else None, None, SS=1.0, scale=sc); cv2.imwrite(f"../out/o_{a[1]}.jpg", im[..., ::-1], [1, 92]); print(a[1], im.mean())
