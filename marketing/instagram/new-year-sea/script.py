"""The words, phrase by phrase, and when each is said. voice/marks.json (made from the recording) wins; before that, a guess at 2.95 words a second, her measured pace."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [("hook", ["South East Asia gets New Year", "in the wrong order."]),
         ("first", ["It starts in the east, in Timor-Leste", "and the far end of Indonesia."]),
         ("two", ["An hour later, it's Manila's turn.", "And Singapore's, all the way over here."]),
         ("jak", ["But Jakarta is further east,", "and it's still eleven o'clock there."]),
         ("bat", ["Even Batam, just across the water", "from Singapore, has an hour to wait."]),
         ("old", ["Singapore used to be half an hour closer.", "Then, on New Year's Eve, 1981,", "its clocks jumped from half past eleven,", "straight to midnight.", "And they stayed there."]),
         ("next", ["Next come Jakarta, Bangkok and Hanoi."]), ("three", ["That's three midnights", "for Indonesia alone.", "End to end, it's almost as far", "as London to New York."]),
         ("last", ["And the last one? Myanmar.", "Just half an hour later."]),
         ("ask", ["So, which midnight is yours?", "Send this to someone", "who gets there before you."]),
         ("print", ["This is a year of skies in Singapore,", "where the days hardly change.", "Get yours at warmsector.com."])]
GAP = dict(hook=1.5, first=.5, two=.4, jak=.45, bat=.35, old=.4, next=1.2, three=.6, last=.6, ask=.6, print=0)
def marks():
    p = os.path.join(HERE, "voice/marks.json")
    if os.path.exists(p): return json.load(open(p, encoding="utf-8"))
    t, m = .35, {}
    for n, ph in LINES:
        m[n] = []
        for s in ph: d = len(s.split()) / 2.95 + .1; m[n].append([round(t, 2), round(t + d, 2)]); t += d + .12
        t += GAP[n]
    m["dur"] = round(t + 2.2, 2); return m
