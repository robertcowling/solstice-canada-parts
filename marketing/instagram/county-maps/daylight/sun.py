"""sun.py: sunrise and sunset in UTC minutes, NOAA's solar equations (good to about a minute in the UK)."""
import math
from datetime import date

R = math.radians
D = math.degrees


def times(lat, lon, day):
    jd = 2451545.0 + (day - date(2000, 1, 1)).days
    jc = (jd - 2451545) / 36525
    L0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    M = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    C = (math.sin(R(M)) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + math.sin(R(2 * M)) * (0.019993 - 0.000101 * jc)
         + math.sin(R(3 * M)) * 0.000289)
    om = 125.04 - 1934.136 * jc
    lam = L0 + C - 0.00569 - 0.00478 * math.sin(R(om))
    eps = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60 + 0.00256 * math.cos(R(om))
    dec = math.asin(math.sin(R(eps)) * math.sin(R(lam)))
    y = math.tan(R(eps / 2)) ** 2
    eq = 4 * D(y * math.sin(2 * R(L0)) - 2 * e * math.sin(R(M)) + 4 * e * y * math.sin(R(M)) * math.cos(2 * R(L0))
               - 0.5 * y * y * math.sin(4 * R(L0)) - 1.25 * e * e * math.sin(2 * R(M)))
    ha = D(math.acos(math.cos(R(90.833)) / (math.cos(R(lat)) * math.cos(dec)) - math.tan(R(lat)) * math.tan(dec)))
    noon = 720 - 4 * lon - eq
    return noon - 4 * ha, noon + 4 * ha


def hm(m):
    m = int(m + 0.5)
    return f"{m // 60:02d}:{m % 60:02d}"
