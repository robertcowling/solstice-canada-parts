"""The clock, in seconds, set by the voice. The scene, the words and the sound all read it."""
FPS = 30
s = lambda t: round(t * FPS)
# line: when the voice starts it, how long it lasts (bf_emma at speed .9)
VO = dict(hook=(.35, 2.37), born=(5.0, 3.03), key=(9.5, 3.63), school=(17.0, 1.83), cold=(24.2, 3.18), hot=(32.4, 2.39), all=(38.2, 3.01), print=(43.0, 1.92), who=(49.2, 1.86), url=(52.0, 3.11))
DIVE = (s(2.5), s(5.2))        # all but the first day sinks away
GROW = [(0, 0), (s(8.6), 0), (s(9.4), 6), (s(12.7), 252), (s(13.9), 300), (s(17.0), 1600), (s(19.6), 1640), (s(23.9), 7923), (s(28.4), 7926), (s(32.4), 13560), (s(33.0), 13580), (s(37.6), 13751), (10**6, 13751)]      # days lived by each frame
SCHOOL, COLD, HOT = (s(16.6), s(19.6)), (s(24.0), s(28.4)), (s(32.2), s(36.6))      # the days picked out
FLAT = (s(42.2), s(44.4)); PLATES = s(45.6); WALL = s(46.0); END = s(56.4)
