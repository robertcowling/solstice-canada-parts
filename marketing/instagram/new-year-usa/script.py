"""The words, phrase by phrase, and when each is said. voice/marks.json (made from the recording) wins; before that, a guess at 2.95 words a second, her measured pace."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [("hook", ["America's New Year starts", "at nine in the morning."]),
         ("gua", ["That's nine o'clock in New York,", "when it's midnight in Guam.", "It's an American island, fifteen hours ahead.", "Its slogan? Where America's day begins."]),
         ("go", ["From there, midnight takes twenty-one hours", "to reach the rest of America."]),
         ("pic", ["In Mount Olive, North Carolina,", "they drop a giant pickle,", "at seven in the evening.", "Why seven? Because that's midnight in Greenwich.", "So it counts, and you're in bed by nine."]),
         ("pue", ["Puerto Rico is an hour before New York.", "Some people throw a bucket of water outside,", "to wash the old year away."]),
         ("nyc", ["Then, New York.", "They first dropped the ball in 1907.", "And when it lands, they play this."]),
         ("aul", ["It's an old Scottish song,", "made famous here by a Canadian,", "on the radio, in 1929."]),
         ("wes", ["Chicago's next.", "Then Idaho, where they drop a giant potato.", "And Los Angeles, three hours after New York."]),
         ("ala", ["Alaska has a little island", "where you can look across the water", "and see tomorrow.", "That's Russia, less than three miles away,", "and twenty-one hours ahead."]),
         ("haw", ["Hawaii waits another hour."]),
         ("sam", ["And last of all, American Samoa.", "By now, in New York,", "it's six in the morning on New Year's Day."]),
         ("ask", ["So, which midnight is yours?", "Send this to someone in a different one."]),
         ("print", ["This is a year of skies in New York.", "Get yours at warmsector.com."])]
GAP = dict(hook=1.4, gua=.7, go=.7, pic=.7, pue=.7, nyc=4.8, aul=.8, wes=.8, ala=.7, haw=.5, sam=.8, ask=.7, print=0)
def marks():
    p = os.path.join(HERE, "voice/marks.json")
    if os.path.exists(p): return json.load(open(p, encoding="utf-8"))
    t, m = .35, {}
    for n, ph in LINES:
        m[n] = []
        for s in ph: d = len(s.split()) / 2.95 + .1; m[n].append([round(t, 2), round(t + d, 2)]); t += d + .12
        t += GAP[n]
    m["dur"] = round(t + 2.2, 2); return m
