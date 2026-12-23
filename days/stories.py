"""What each year got, in Bristol. `python stories.py DAILY.npz` checks every line: "the ...est" must rank first since 1940, "a ..." in the top ten, or be a national event below."""
T = """1940 a freezing January|1941 a bitter April|1942 a frozen February|1943 a warm April|1944 a bone-dry March|1945 a freezing January|1946 a chilly June|1947 the hottest August|1948 a soaking January|1949 a hot September
1950 a freezing December|1951 the wettest November|1952 the coldest September|1953 a bone-dry January|1954 the coldest July|1955 a freezing March|1956 a freezing February|1957 the warmest March|1958 a cold March|1959 the driest September
1960 a soaking October|1961 the driest March|1962 the coldest March|1963 the big freeze|1964 a cold October|1965 a chilly July|1966 a cold November|1967 the wettest May|1968 a soaking September|1969 a warm October
1970 a cold April|1971 a bone-dry September|1972 the coldest June|1973 a chilly October|1974 the coldest October|1975 a hot August|1976 the heatwave|1977 a chilly June|1978 a cold April|1979 a freezing January
1980 a chilly July|1981 a freezing December|1982 a soaking June|1983 a scorching July|1984 the driest April|1985 a cold November|1986 a frozen February|1987 the Great Storm|1988 a soaking January|1989 a hot May
1990 a balmy February|1991 a chilly June|1992 a cold October|1993 a chilly October|1994 the warmest November|1995 a scorching August|1996 the coldest May|1997 the driest January|1998 a soaking April|1999 the wettest August
2000 a soaking April|2001 the warmest October|2002 a mild February|2003 a scorching August|2004 a soaking August|2005 a warm October|2006 a scorching July|2007 the wettest July|2008 a hot May|2009 a soaking July
2010 the coldest December|2011 the warmest April|2012 the wettest June|2013 a freezing March|2014 a soaking February|2015 the warmest December|2016 a hot September|2017 a warm March|2018 the Beast from the East|2019 a warm March
2020 the driest May|2021 a soaking May|2022 the first 40° day|2023 the hottest September|2024 the warmest February|2025 a scorching June|2026 the hottest July"""
STORY = {int(x[:4]): x[5:] for x in T.replace("\n", "|").split("|")}
EVENT = {1963: "cold", 1976: "hot", 1987: "wet", 2018: "cold", 2022: "hot"}     # known by name across Britain
KIND = dict(hot="hottest warmest hot warm scorching balmy mild", cold="coldest cold chilly freezing frozen bitter", wet="wettest soaking", dry="driest bone-dry")
def kind(y): return EVENT.get(y) or next(k for k, w in KIND.items() if STORY[y].split()[1] in w.split())
if __name__ == "__main__":
    import sys, calendar, numpy as np
    z = np.load(sys.argv[1]); assert sorted(STORY) == list(range(1940, 2027)); mon = list(calendar.month_name); bad = 0
    for y, s in STORY.items():
        if y in EVENT: continue
        a, *_, m = s.split(); k = kind(y); m = mon.index(m); v = z["t"] if k in ("hot", "cold") else z["rain"]
        every = {q: v[(z["y"] == q) & (z["m"] == m)] for q in range(1940, 2027)}; val = {q: (w.mean() if k in ("hot", "cold") else w.sum()) for q, w in every.items() if len(w) >= 28}
        r = 1 + sum((w > val[y]) if k in ("hot", "wet") else (w < val[y]) for w in val.values()); ok = r == 1 if a == "the" else r <= 10; bad += not ok
        if not ok: print("NOT TRUE:", y, s, "ranks", r)
    print("all true" if not bad else f"{bad} wrong")
