"""The words, phrase by phrase. voice/marks.json (from cut.py) says when each is said."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [("hook", ["America's New Year starts", "at nine in the morning.", "Nine in the morning... where?"]),
         ("gua", ["That's nine o'clock in New York,", "when it's midnight in Guam.", "It's an American island, fifteen hours ahead.", "Its slogan? Where America's day begins."]),
         ("go", ["From there, midnight takes twenty-one hours", "to reach the rest of America."]),
         ("pic", ["In Mount Olive, North Carolina,", "they drop a giant pickle,", "at seven in the evening.", "Why seven? Because that's midnight in Greenwich.", "So it counts, and you're in bed by nine."]),
         ("pue", ["Puerto Rico is an hour before New York.", "Some people throw a bucket of water outside,", "to wash the old year away."]),
         ("nyc", ["Then, New York.", "They first dropped the ball in 1907.", "This one weighs six tons.", "And when it lands, they play this."]),
         ("aul", ["It's an old Scottish song,", "made famous here by a Canadian,", "on the radio, in 1929."]),
         ("wes", ["Chicago's next.", "Then Idaho, where they drop a giant potato.", "And Los Angeles, three hours after New York."]),
         ("ala", ["Alaska has a little island", "where you can look across the water", "and see tomorrow.", "That's Russia, less than three miles away,", "and twenty-one hours ahead."]),
         ("haw", ["Hawaii waits another hour."]),
         ("sam", ["And last of all, American Samoa.", "By now, in New York,", "it's six in the morning on New Year's Day."]),
         ("ask", ["So, which midnight is yours?"]),
         ("print", ["What was the weather doing,", "the day you were born?", "We'll draw it for you,", "in maps.", "warmsector.com"])]
def marks(): return json.load(open(os.path.join(HERE, "voice/marks.json"), encoding="utf-8"))
