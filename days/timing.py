"""The clock of the film, shared by the 3D scene and the words. 30 fps, cut to the track at 95.7 beats a minute."""
FPS, BEAT = 30, 18.81
b = lambda n: round(n * BEAT)
HOOK = (0, b(6.6))                       # One of these is the day you were born.
Y99 = (b(7.3), b(11.5))                # Born in '99?
Y87 = (b(11.6), b(16))
Y76 = (b(16.1), b(19))
Y63 = (b(19.1), b(22.8))
ALL = (b(25), b(29.8))                 # every day since 1940
ONE = (b(31.2), b(36))                 # one birthday
SINCE = (b(36), b(43))                 # every day since
PLATES = b(45) + 14                    # 3D frames rendered, with a tail for the crossfade
WALL = b(47.5)                         # the pull back to the wall starts
END = b(58.5)
