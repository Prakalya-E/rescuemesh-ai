"""FloodNet segmentation classes (Track 1). The mask encoding is confirmed against the real files in step 3.3."""

FLOODNET_CLASSES = [
    "background",
    "building_flooded",
    "building_non_flooded",
    "road_flooded",
    "road_non_flooded",
    "water",
    "tree",
    "vehicle",
    "pool",
    "grass",
]

# Classes that mean "flood damage" for the area summary in /vision/analyze
FLOODED_CLASSES = ("building_flooded", "road_flooded", "water")