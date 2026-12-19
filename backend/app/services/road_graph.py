"""Pure-numpy road topology: split roads where they meet, so side streets connect to the road they join.

OSM roads are long lines that other roads join in the MIDDLE. Treating only each line's two end points as
junctions leaves most of the network disconnected. Here a line is cut at every vertex it shares with another line.
"""
import numpy as np

KEY_SCALE = 10_000_000          # vertex key = round(lon * 1e5) * KEY_SCALE + round(lat * 1e5)  (about 1 m resolution)


def _haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def split_at_junctions(lines):
    """lines: list of (N, 2) arrays of (lon, lat). Returns a list of (source_line_index, (M, 2) array, length_km).

    A line is cut at every interior vertex that another line also has. Lines that share no vertex are returned whole.
    """
    if not lines:
        return []
    lens = np.array([len(x) for x in lines])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    xy = np.concatenate(lines).astype(np.float64)
    keys = np.round(xy[:, 0] * 1e5).astype(np.int64) * KEY_SCALE + np.round(xy[:, 1] * 1e5).astype(np.int64)
    line_id = np.repeat(np.arange(len(lines)), lens)

    # a vertex is a junction when two or more DIFFERENT lines contain it
    order = np.lexsort((line_id, keys))
    k, lid = keys[order], line_id[order]
    shared = np.unique(k[1:][(k[1:] == k[:-1]) & (lid[1:] != lid[:-1])])
    is_cut = np.isin(keys, shared)

    # cumulative length along the concatenated vertices (boundary steps between lines cancel out in differences)
    step = np.zeros(len(xy))
    step[1:] = _haversine_km(xy[:-1, 1], xy[:-1, 0], xy[1:, 1], xy[1:, 0])
    cum = np.cumsum(step)

    out = []
    for i in range(len(lines)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        cuts = np.unique(np.concatenate([[0], np.flatnonzero(is_cut[a:b]), [b - a - 1]]))
        for s, e in zip(cuts[:-1], cuts[1:]):
            out.append((i, xy[a + s:a + e + 1], float(cum[a + e] - cum[a + s])))
    return out


def min_distance_km(latlon, clat, clon):
    """Shortest distance from the point (clat, clon) to a polyline given as an (N, 2) array of (lat, lon)."""
    kx, ky = 111.32 * np.cos(np.radians(clat)), 110.57          # km per degree, local flat approximation
    x = (latlon[:, 1] - clon) * kx
    y = (latlon[:, 0] - clat) * ky
    if len(x) == 1:
        return float(np.hypot(x[0], y[0]))
    ax, ay, bx, by = x[:-1], y[:-1], x[1:], y[1:]
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = np.where(seg2 > 0, np.clip(-(ax * dx + ay * dy) / np.where(seg2 > 0, seg2, 1), 0, 1), 0)
    return float(np.min(np.hypot(ax + t * dx, ay + t * dy)))
