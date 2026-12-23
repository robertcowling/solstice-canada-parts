"""grade.py: Blender's linear pictures to the film's look (the same tone curve as the ground shots). grade(path, t) -> 1080x1920 RGB"""
import cv2, numpy as np
def grade(p, k=0, expo=6.):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535 * expo; s = a.shape[1] / 1080; br = np.maximum(a - .55, 0); a = a + cv2.GaussianBlur(br, (0, 0), 9 * s) * .35 + cv2.GaussianBlur(br, (0, 0), 38 * s) * .30 + cv2.GaussianBlur(a, (0, 0), 60 * s) * .05; x = a * (2.51 * a + .03) / (a * (2.43 * a + .59) + .14); x = np.clip(x, 0, 1) ** (1 / 2.1); return np.clip((x + np.random.default_rng(k).normal(0, .006, x.shape[:2])[..., None]) * 255, 0, 255).astype(np.uint8)
if __name__ == "__main__": import sys; cv2.imwrite(sys.argv[2], np.hstack([grade(p)[..., ::-1] for p in sys.argv[3:]]) if sys.argv[1] == "sheet" else 0)
