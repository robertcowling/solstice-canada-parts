"""The clock, in seconds, set by the voice. The scene, the words and the sound all read it."""
FPS = 30
s = lambda t: round(t * FPS)
# line: when the voice starts it, how long it lasts (cut.py). The question comes last, so the loop runs straight into the first line
VO = dict(hook=(.12, 3.41), born=(3.85, 3.6), key=(7.75, 4.22), school=(13.0, 1.61), cold=(17.1, 3.76), hot=(22.8, 2.53), all=(26.2, 4.24), print=(30.8, 1.81), url=(33.1, 3.36), who=(36.6, 1.82))
DIVE = (s(2.2), s(4.5))        # all but the first day sinks away
GROW = [(0, 0), (s(7.3), 0), (s(7.9), 6), (s(10.9), 252), (s(11.6), 300), (s(13.1), 1600), (s(14.7), 1640), (s(17.1), 7923), (s(20.6), 7926), (s(23.1), 13560), (s(23.4), 13580), (s(26.2), 13751), (10**6, 13751)]      # days lived by each frame
SCHOOL, COLD, HOT = (s(12.8), s(14.8)), (s(16.9), s(20.9)), (s(22.8), s(25.6))      # the days picked out
FLAT = (s(30.4), s(32.0)); PLATES = s(32.8); WALL = s(33.0); END = s(39.2)
