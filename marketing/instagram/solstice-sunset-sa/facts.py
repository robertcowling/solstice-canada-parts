"""facts.py: every figure the South America solstice Reel says, from sun.py (NOAA), 21 December 2026.

Clocks in December 2026 (check each on timeanddate.com before stating it): Argentina, Uruguay, Paraguay,
Brasilia time, Suriname, French Guiana, Chile (continental summer time; Magallanes all year) UTC-3;
Bolivia, Venezuela, Guyana, Amazonas UTC-4; Peru, Ecuador, Colombia UTC-5.
"""
import math, sys, os
from datetime import date
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../county-maps/daylight"))
from sun import times

DAY = date(2026, 12, 21)
PLACES = {
    "Punta Gallinas": (12.458, -71.667, -5), "Caracas": (10.48, -66.90, -4), "Georgetown": (6.80, -58.16, -4),
    "Bogota": (4.711, -74.072, -5), "Macapa": (0.034, -51.07, -3), "Quito": (-0.180, -78.468, -5),
    "Manaus": (-3.119, -60.022, -4), "Ponta do Seixas": (-7.155, -34.793, -3), "Lima": (-12.046, -77.043, -5),
    "Brasilia": (-15.794, -47.882, -3), "La Paz": (-16.500, -68.150, -4), "Rio": (-22.907, -43.173, -3),
    "Sao Paulo": (-23.551, -46.633, -3), "Asuncion": (-25.264, -57.576, -3), "Santiago": (-33.449, -70.669, -3),
    "Buenos Aires": (-34.604, -58.382, -3), "Montevideo": (-34.901, -56.164, -3), "Punta Arenas": (-53.163, -70.917, -3),
    "Ushuaia": (-54.801, -68.303, -3), "Puerto Williams": (-54.934, -67.608, -3), "Cape Horn": (-55.98, -67.27, -3),
}

def fmt(m):
    m = int(m) % 1440
    return f"{m // 60 % 12 or 12}:{m % 60:02d}{'am' if m < 720 else 'pm'}"

def hmn(m):
    m = int(round(m)); return f"{m // 60}h {m % 60:02d}m"

def length(lat, lon, d):
    sr, ss = times(lat, lon, d); return ss - sr

if __name__ == "__main__":
    for n, (lat, lon, off) in PLACES.items():
        sr, ss = times(lat, lon, DAY)
        dec = -23.435
        noon_alt = 90 - abs(lat - dec)
        min_alt = -(90 - abs(lat + dec)) if lat < 0 else None
        l31 = length(lat, lon, date(2027, 1, 31))
        print(f"{n:16s} rise {fmt(sr + off*60):8s} set {fmt(ss + off*60):8s} UTC {int(ss)//60:02d}:{int(ss)%60:02d}  "
              f"light {hmn(ss-sr)}  31Jan {hmn(l31)} ({l31-(ss-sr):+.0f}m)  noon {noon_alt:.1f}  "
              f"midnight {'' if min_alt is None else f'{min_alt:.1f}'}")
    for h in range(11, 18):
        lo, hi = -60.0, 15.0
        for _ in range(50):
            m = (lo + hi) / 2
            lo, hi = (lo, m) if length(m, -60, DAY) > h * 60 else (m, hi)
        print(h, "hours at lat", round(lo, 2))
