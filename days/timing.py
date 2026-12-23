"""The clock of the film, shared by the 3D scene and the words. 30 fps, cut to the track at 95.7 beats a minute."""
FPS, BEAT = 30, 18.81
b = lambda n: round(n * BEAT)
HOOK = (0, b(7))                       # One of these is the day you were born.
FIND = (b(7), b(13))                   # Keep going. Find your year.
S76 = (b(13), b(17.5))                   # Born in '76?
S63 = (b(17.5), b(22))                   # Born in '63?
ALL = (b(22), b(27))                   # every day since 1940
ONE = (b(27), b(32))                   # one birthday
SINCE = (b(32), b(39))                 # every day since
FLAT = (b(39), b(41))                  # the blocks sink into the paper
PLATES = b(41) + 14                    # 3D frames rendered, with a tail for the crossfade
WALL = b(43.5)                         # the pull back to the wall starts
END = b(56)
