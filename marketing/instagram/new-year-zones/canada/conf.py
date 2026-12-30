"""Canada, New Year 2027: five midnights, not six. Offsets: IANA tzdata 2026.6 (Manitoba, Alberta, B.C. and N.W.T. stopped changing clocks in 2026)."""
TEX = None; GRID = (-142, -50, 41, 72, 16); SNOW = .9; TILT = 0; HOUR = 27.2; WAVE = 55; BOOM = .9; SHOWN = 5.9; FINALE = (5, 4, 3, 1)
COL = {1: (255, 104, 170), 2: (62, 224, 200), 3: (255, 214, 92), 4: (164, 124, 255), 5: (70, 164, 255)}
HOME = {1: (47.56, -52.71), 2: (44.65, -63.57), 3: (43.65, -79.38), 4: (51.05, -114.07), 5: (49.28, -123.12)}
HIT = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
W_, G = (248, 248, 252), (255, 214, 92)
WIDE_VIEW = (60.0, -96.0, 1.30)
KEYS = [("one", 1.2, (53.0, -63.0, .72)), ("two", 1.2, (54.0, -70.0, .86)), ("three", 1.6, (54.5, -86.0, .92)), ("four", 1.5, (57.0, -106.0, .95)), ("five", 1.5, (57.0, -114.0, .95)), ("ask", 1.8, (60.0, -96.0, 1.30))]
def towns(AT, HIT, END):
    ask = AT["ask"] + .4
    def st(z, until): return ("midnight", HIT[z] - .1, until)
    return [("St. John's", 47.56, -52.71, 1, "r", -18, -22, AT["one"] - .2, AT["ask"], st(1, HIT[2] + 1)),
            ("Halifax", 44.65, -63.57, 2, "l", 18, 26, AT["two"] - .2, AT["four"], st(2, HIT[3])),
            ("Toronto", 43.65, -79.38, 3, "r", -10, 36, AT["three"], AT["ask"], st(3, HIT[4])),
            ("Montreal", 45.50, -73.57, 3, "m", 0, -30, AT["three"] + .7, AT["four"], None),
            ("Winnipeg", 49.90, -97.14, 3, "m", 0, -68, AT["three"] + 2.4, AT["ask"], ("midnight too", AT["three"] + 2.6, AT["four"] + 1)),
            ("Calgary", 51.05, -114.07, 4, "m", 0, 30, AT["four"], AT["ask"], st(4, HIT[5])),
            ("Edmonton", 53.55, -113.49, 4, "l", 18, -26, AT["four"] + .5, AT["five"], None),
            ("Vancouver", 49.28, -123.12, 5, "l", -40, 40, AT["five"] - .2, AT["ask"], st(5, ask))]
def big(num, col, lines, sub):
    rows = [(318, num, "g", 196, col)] + [(462 + 72 * i, l, "g", 62, W_) for i, l in enumerate(lines)]
    return rows + ([(462 + 72 * len(lines) + 6, sub, "i", 34, col)] if sub else [])
def cards(AT):
    g = .3
    return [(-1, AT["six"] - .1, [(306, "Canada", "g", 250, W_), (462, "just lost a midnight", "g", 90, G)]),
            (AT["six"], AT["one"] - g, [(306, "6  →  5", "g", 180, G), (450, "midnights, since last New Year", "g", 58, W_)]),
            (AT["one"], AT["two"] - g, big("1", COL[1], ["Newfoundland, on its", "very own half hour"], "3:30am GMT")),
            (AT["two"], AT["three"] - g, big("2", COL[2], ["Then the Maritimes"], "4am GMT")),
            (AT["three"], AT["three"] + 2.3, big("3", COL[3], ["Toronto, Ottawa", "and Montreal"], "5am GMT")),
            (AT["three"] + 2.35, AT["four"] - g, big("3", COL[3], ["And this year,", "Winnipeg too"], "5am GMT")),
            (AT["four"], AT["five"] - g, big("4", COL[4], ["Calgary and Edmonton, now", "in step with Saskatchewan"], "6am GMT")),
            (AT["five"], AT["ask"] - g, big("5", COL[5], ["Vancouver: an hour", "sooner than last year"], "7am GMT")),
            (AT["ask"], AT["step"] - .1, [(330, "Which midnight", "g", 116, W_), (460, "is yours?", "g", 116, G)])]
PRINT = "skies_2025_winnipeg_paper_A3.png"; FOCUS = (.80, .28); ZOOM = 3.3
END_A = [("See that step?", 96, W_), ("The clocks going back", 66, G)]
