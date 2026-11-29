import numpy as np


FEATURES = ('box_contact', 'wall_contact', 'y_edge', 'x_edge', 'z', 'overhang', 'support')
BIG = np.array([.1, .1, .15, .2, -.1, 0, 0])
SMALL = np.array([.2, 0, 0, 0, -.1, .01, 0])
