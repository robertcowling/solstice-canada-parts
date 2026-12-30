"""South Asia, New Year 2027: four midnights in one hour (IANA tzdata 2026.6). Soft glows round cities, never borders: they are disputed. Afghanistan is left out: New Year is not celebrated there under the Taliban."""
TEX = ("india", (60, 102, 0, 40, 72)); GRID = (58, 104, -2, 40, 16); SNOW = 0.; TILT = 0; HOUR = 17.6; WAVE = 30; BOOM = .85; SHOWN = 2.6; FINALE = (4, 3, 2, 1)
COL = {1: (62, 224, 200), 2: (255, 104, 170), 3: (255, 214, 92), 4: (164, 124, 255)}
HOME = {1: (23.81, 90.41), 2: (27.72, 85.32), 3: (21.15, 78.0), 4: (30.0, 69.5)}
HIT = {1: "one", 2: "two", 3: "three", 4: "four"}
W_, G = (248, 248, 252), (255, 214, 92)
WIDE_VIEW = (22.0, 80.0, .92)
KEYS = [("one", 1.2, (24.0, 87.0, .62)), ("two", 1.4, (26.0, 85.0, .50)), ("border", 2.0, (26.6, 84.9, .34)), ("three", 1.6, (21.0, 80.0, .86)), ("four", 1.4, (24.0, 72.0, .86)), ("ask", 1.8, (22.0, 80.0, .92))]
def towns(AT, HIT, END):
    ask = AT["ask"] + .4; B, T = AT["border"], AT["three"]
    def st(z, until): return ("midnight", HIT[z] - .1, until)
    return [("Dhaka", 23.81, 90.41, 1, "l", 18, 18, AT["one"] - .2, B, st(1, HIT[2] + .8)),
            ("Thimphu", 27.47, 89.64, 1, "l", 18, -28, AT["one"] + .4, AT["two"], None),
            ("Kathmandu", 27.72, 85.32, 2, "r", -18, -30, AT["two"] - .2, B, st(2, B)),
            ("Birgunj", 27.01, 84.88, 2, "m", 0, -84, B + .2, T - .2, ("midnight", B + .5, T - .2)),
            ("Raxaul", 26.98, 84.85, 3, "m", 0, 46, B + 1.4, T - .2, ("11.45pm", B + 1.6, T - .2)),
            ("Delhi", 28.61, 77.21, 3, "m", 0, -34, T, AT["ask"], st(3, HIT[4])),
            ("Mumbai", 19.08, 72.88, 3, "r", -18, 8, T + .3, AT["ask"], None),
            ("Chennai", 13.08, 80.27, 3, "l", 18, 0, T + .6, AT["ask"], None),
            ("Kolkata", 22.57, 88.36, 3, "r", -14, 22, T + .9, AT["four"], None),
            ("Colombo", 6.93, 79.86, 3, "r", -18, 10, T + 1.2, AT["ask"], None),
            ("Karachi", 24.86, 67.01, 4, "m", 0, 30, AT["four"] - .2, AT["ask"], st(4, ask)),
            ("Lahore", 31.55, 74.34, 4, "r", -18, -20, AT["four"] + .4, AT["ask"], None),
            ("Malé", 4.18, 73.51, 4, "r", -18, 10, AT["four"] + 1.2, AT["ask"], None)]
def big(num, col, lines, sub):
    rows = [(318, num, "g", 196, col)] + [(462 + 72 * i, l, "g", 62, W_) for i, l in enumerate(lines)]
    return rows + ([(462 + 72 * len(lines) + 6, sub, "i", 34, col)] if sub else [])
def cards(AT):
    g = .3
    return [(-1, AT["one"] - .1, [(306, "India", "g", 270, W_), (466, "four midnights in one hour", "g", 82, G)]),
            (AT["one"], AT["two"] - g, big("1", COL[1], ["Bangladesh and Bhutan", "go first"], "6pm GMT")),
            (AT["two"], AT["border"] - g, big("2", COL[2], ["Nepal, with a quarter", "hour all of its own"], "6:15pm GMT")),
            (AT["border"], AT["three"] - g, big("2", COL[2], ["Walk into India here and", "have midnight twice"], None)),
            (AT["three"], AT["four"] - g, big("3", COL[3], ["India and Sri Lanka:", "over a billion at once"], "6:30pm GMT")),
            (AT["four"], AT["ask"] - g, big("4", COL[4], ["Pakistan and", "the Maldives"], "7pm GMT")),
            (AT["ask"], AT["step"] - .1, [(330, "Which midnight", "g", 116, W_), (460, "is yours?", "g", 116, G)])]
PRINT = "skies_2025_mumbai_paper_A3.png"; FOCUS = (.55, .36); ZOOM = 2.7
END_A = [("See the grey?", 100, W_), ("That's the monsoon", 74, G)]
