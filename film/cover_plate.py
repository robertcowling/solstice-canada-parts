import cv2, os, storm as S, lights as L
os.makedirs("../out", exist_ok=True)
for k, (s, cy, d, ti) in enumerate(((.42, 1420, .046, 62), (2.0, 1420, .044, 60), (.42, 1380, .040, 64))): cv2.imwrite(f"../out/cover{k}.png", S.render(S.look(9.62, -71.5, 200, ti, d, cy=cy), 3.2 + s * 4 / 3600, .4, L.real(s, 3.2, 4, .24), None, None, SS=2., scale=1., STEPS=90, CS=.8, gain=1.05)[..., ::-1])
