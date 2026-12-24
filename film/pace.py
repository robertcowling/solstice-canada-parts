"""pace.py: the seventh cut's clock. New film seconds -> the older timeline the pictures and labels were drawn to; and which take of the voice plays when."""
import numpy as np
from scipy.interpolate import PchipInterpolator as P
VO = [(.15, 0., 4.12), (4.45, 4.66, 7.02), (6.80, 7.41, 8.66), (8.05, 8.80, 13.95), (13.25, 14.78, 17.2), (15.75, 17.82, 22.35), (20.35, 22.78, 27.45), (34.95, 28.26, 29.4), (36.20, 30.20, 33.1), (39.25, 33.80, 40.6), (46.45, 49.06, 55.35), (53.05, 56.14, 58.65), (55.95, 59.42, 61.7)]      # starts at, from, to (seconds in voice/take1.wav)
SPK, WHY, SEA, OUT, PR, END, DUR, OLD = 25.75, 34.80, 46.05, 51.62, 55.72, 56.2, 66.1, 69.88
_a = P(*zip((0, .15), (3.9, 4.0), (4.40, 4.95), (6.75, 7.85), (7.90, 9.2), (12.8, 14.15), (13.5, 15.18), (15.80, 18.22), (19.95, 22.45), (20.40, 23.13), (22.75, 25.50), (25.75, 28.42))); _b = P(*zip((34.80, 28.46), (36.2, 30.45), (39.3, 34.15), (46.05, 41.1))); _c = P(*zip((51.62, 54.6), (53.15, 56.5), (55.72, 59.5), (56.2, 60.05)))
def old(t):
    if t < SPK: return float(_a(t))
    if t < WHY: return None                                                 # sparks.py: one square kilometre in a year
    if t < SEA: return float(_b(t))
    if t < OUT: return t - OUT + 54.6 - 1e-7
    if t < PR: return float(_c(t))
    return 59.5 + t - PR
def spoken(w):
    """words of the take, moved to where they are said now"""
    o = []
    for n, a, b in VO: o += [[x - a + n, y - a + n, s] for x, y, s in w if a - .05 <= (x + y) / 2 < b]
    return o
