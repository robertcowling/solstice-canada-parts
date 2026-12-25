"""The words, phrase by phrase, and when each is said. voice/marks.json (made from the recording) wins; before that, a guess at 2.95 words a second, her measured pace."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [("hook", ["In Lapland, there's a New Year party", "with two midnights."]),
         ("two", ["It's right on the border.", "On the Finnish side, midnight comes first.", "So they count down, and set off the fireworks.", "Then they turn to Sweden, wait an hour,", "and do it all again."]),
         ("one", ["That second midnight is a big one.", "It lands right across Europe at once,", "from the Arctic to the south of Spain."]),
         ("den", ["In Denmark, they climb on the sofa,", "and jump into the new year."]),
         ("ger", ["In Germany, millions sit down to watch", "a British comedy sketch from 1963.", "Britain has barely heard of it."]),
         ("vie", ["And in Vienna, the cathedral bell rings.", "Then the radio plays this."]),
         ("dan", ["The Blue Danube.", "The real one runs through ten countries,", "more than any other river on Earth.", "And where it meets the sea,", "the new year is already an hour old."]),
         ("lon", ["An hour later, it's London.", "And Scotland, which celebrates so hard", "it gets an extra day off."]),
         ("ice", ["Iceland's clocks strike twelve too.", "But by the sun, it's only half past ten."]),
         ("azo", ["And the last midnight in Europe", "is out here, in the Azores.", "Nine little islands,", "nearly a thousand miles into the Atlantic."]),
         ("ask", ["So, who would you take", "to the party with two midnights?"]),
         ("print", ["This is a year of skies in Lapland,", "from white nights to dark winter.", "Get yours at warmsector.com."])]
GAP = dict(hook=1.4, two=.7, one=.7, den=.5, ger=.6, vie=4.6, dan=.8, lon=.9, ice=.7, azo=.8, ask=.7, print=0)
def marks():
    p = os.path.join(HERE, "voice/marks.json")
    if os.path.exists(p): return json.load(open(p, encoding="utf-8"))
    t, m = .35, {}
    for n, ph in LINES:
        m[n] = []
        for s in ph: d = len(s.split()) / 2.95 + .1; m[n].append([round(t, 2), round(t + d, 2)]); t += d + .12
        t += GAP[n]
    m["dur"] = round(t + 2.2, 2); return m
