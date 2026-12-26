"""The words, phrase by phrase, and when each is said. voice/marks.json (made from the recording) wins; before that, a guess at 2.6 words a second."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [("hook", ["South America gets New Year", "five times."]),
         ("first", ["It starts here, on a tiny Brazilian island,", "far out in the Atlantic."]), ("rio", ["It's already 2027.", "But in Rio, it's still eleven o'clock."]),
         ("big", ["An hour later, the big one.", "Rio, Buenos Aires and Santiago,", "all at the same moment."]),
         ("wave", ["In Rio, people in white", "jump seven waves,", "with a wish for each one."]),
         ("ama", ["Then midnight slips into", "the heart of the Amazon,", "with hardly a light."]),
         ("west", ["Next, Bogotá.", "Some people run round the block", "with an empty suitcase,", "hoping for a year of travel."]),
         ("four", ["Then the far west of Brazil.", "That's four midnights", "for Brazil alone."]),
         ("isl", ["At that same moment, Easter Island,", "two hours behind the rest of Chile."]),
         ("gal", ["And the very last?", "The Galápagos Islands,", "four hours after the first."]), ("ask", ["So, which one is yours?"]),
         ("print", ["This is Rio last New Year,", "the whole week in maps.", "We can draw yours, for any place, any week.", "From Warm Sector."])]
GAP = dict(hook=1.1, first=.35, rio=.9, big=.9, wave=1.0, ama=.9, west=.7, four=.9, isl=.9, gal=1.2, ask=2.6, print=0)
def marks():
    p = os.path.join(HERE, "voice/marks.json")
    if os.path.exists(p): return json.load(open(p, encoding="utf-8"))
    t, m = .35, {}
    for n, ph in LINES:
        m[n] = []
        for s in ph: d = len(s.split()) / 2.75 + .12; m[n].append([round(t, 2), round(t + d, 2)]); t += d + .12
        t += GAP[n]
    m["dur"] = round(t + 2.6, 2); return m
