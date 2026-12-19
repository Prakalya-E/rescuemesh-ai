"""Class definitions for the water labels this project actually has (Sen1Floods11, Sentinel-1 radar).

Label values in the label files: -1 no data (ignored in training and scoring), 0 not water, 1 water.
These replace the earlier FloodNet class list, a dataset that was never downloaded.
"""
from ml.vision.sen1floods11 import CLASS_NAMES, NO_DATA, NUM_CLASSES  # noqa: F401  (re-exported)

LABEL_MEANING = {NO_DATA: "no data (ignored)", 0: "not water", 1: "water"}
WATER_CLASS = 1
