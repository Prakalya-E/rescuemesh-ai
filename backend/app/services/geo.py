"""Geospatial engine: nearest facilities + road-network routing (NetworkX).

Roads come from the zone shapefiles. Only a window (~1 deg each way) around the
origin is read, so the 700 MB files never load whole. Roads are cut where they meet so side streets connect to the
road they join. Roads are treated as two-way (emergency vehicles); one-way rules are ignored.
Travel times use fixed assumed speeds per road class (or the OSM maxspeed); there is no live traffic or flood data.
Blocked areas are supplied by the caller (reported closures); the system never guesses road conditions.
"""
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyogrio import read_info

from . import road_graph

ROOT = Path(__file__).resolve().parents[3]
GEO = ROOT / "data" / "geospatial"
HAZ = ROOT / "data" / "processed" / "hazards"

FAC_FILES = {
    "hospital": GEO / "hospitals" / "osm_hospitals_india.csv",
    "shelter": GEO / "shelters" / "osm_shelters_india.csv",
    "fire_station": GEO / "fire_stations" / "osm_fire_stations_india.csv",
    "police": GEO / "police" / "osm_police_stations_india.csv",
}
SKIP = {"footway", "pedestrian", "steps", "path", "cycleway", "bridleway"}
SPEED = {"motorway": 80, "motorway_link": 50, "trunk": 60, "trunk_link": 40, "primary": 50,
         "primary_link": 35, "secondary": 40, "secondary_link": 30, "tertiary": 30,
         "tertiary_link": 25, "unclassified": 25, "residential": 25, "living_street": 10,
         "service": 15}
OFFROAD_KMH = 20.0
MAX_SNAP_KM = 5.0
FALLBACK_SNAP_KM = 1.0     # facility's own road fragment is cut off: allow a short hop onto the origin's network
WINDOW_DEG = 1.0           # road window read around the (rounded) origin; covers an 80 km search radius
RADIUS = {"hospital": 50.0, "shelter": 80.0, "fire_station": 60.0, "police": 40.0}


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def _speed(fclass, maxspeed):
    try:
        ms = float(maxspeed)
        if ms > 0:
            return ms
    except (TypeError, ValueError):
        pass
    f = str(fclass)
    if f.startswith("track"):
        return 15.0
    return float(SPEED.get(f, 20))


# ---------------------------------------------------------------- facilities
@lru_cache(maxsize=8)
def load_facilities(kind: str) -> pd.DataFrame:
    if kind not in FAC_FILES:
        raise KeyError(f"Unknown facility kind: {kind}")
    df = pd.read_csv(FAC_FILES[kind], low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    lat = cols.get("latitude") or cols.get("lat") or next(c for l, c in cols.items() if "lat" in l)
    lon = (cols.get("longitude") or cols.get("lon") or cols.get("lng")
           or next(c for l, c in cols.items() if "lon" in l or "lng" in l))
    out = pd.DataFrame({
        "name": df[cols["name"]] if "name" in cols else "",
        "lat": pd.to_numeric(df[lat], errors="coerce"),
        "lon": pd.to_numeric(df[lon], errors="coerce"),
    })
    for extra in ("phone", "address", "state", "operator"):
        if extra in cols:
            out[extra] = df[cols[extra]]
    out = out.dropna(subset=["lat", "lon"])
    out = out[out.lat.between(6, 38) & out.lon.between(67, 98)].reset_index(drop=True)
    out["name"] = out["name"].fillna("").astype(str)
    out.loc[out.name.str.strip() == "", "name"] = f"Unnamed {kind.replace('_', ' ')}"
    return out


# ---------------------------------------------------------------- road zones
@lru_cache(maxsize=1)
def _zones():
    zones = []
    for shp in sorted((GEO / "roads").rglob("gis_osm_roads_free_1.shp")):
        minx, miny, maxx, maxy = read_info(str(shp))["total_bounds"]
        zones.append((str(shp), (minx, miny, maxx, maxy)))
    return zones


def _candidate_zones(lat, lon):
    hits = [(p, b) for p, b in _zones() if b[0] <= lon <= b[2] and b[1] <= lat <= b[3]]
    hits.sort(key=lambda z: (z[1][2] - z[1][0]) * (z[1][3] - z[1][1]))
    return [p for p, _ in hits]


@lru_cache(maxsize=6)
def _graph(zone_path: str, clat: float, clon: float):
    bbox = (clon - WINDOW_DEG, clat - WINDOW_DEG, clon + WINDOW_DEG, clat + WINDOW_DEG)
    g = gpd.read_file(zone_path, bbox=bbox, engine="pyogrio")
    if g.empty:
        return None
    fclass = g["fclass"] if "fclass" in g.columns else pd.Series([""] * len(g))
    maxspeed = g["maxspeed"] if "maxspeed" in g.columns else pd.Series([0] * len(g))
    lines, speeds = [], []
    for geom, fc, ms in zip(g.geometry, fclass, maxspeed):
        if geom is None or fc in SKIP:
            continue
        parts = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        spd = _speed(fc, ms)
        for ln in parts:
            xy = np.asarray(ln.coords)[:, :2]
            if len(xy) >= 2:
                lines.append(xy)
                speeds.append(spd)
    if not lines:
        return None
    G = nx.Graph()
    for src, xy, km in road_graph.split_at_junctions(lines):
        a = (round(float(xy[0, 1]), 5), round(float(xy[0, 0]), 5))
        b = (round(float(xy[-1, 1]), 5), round(float(xy[-1, 0]), 5))
        if a == b:
            continue
        w = km / speeds[src] * 60.0
        if G.has_edge(a, b) and G[a][b]["w"] <= w:
            continue
        G.add_edge(a, b, w=w, km=km, start=a, xy=np.ascontiguousarray(xy[:, ::-1]))
    if G.number_of_nodes() == 0:
        return None
    comps = [c for c in nx.connected_components(G) if len(c) >= 100]
    if not comps:
        comps = [max(nx.connected_components(G), key=len)]
    G = G.subgraph(set().union(*comps)).copy()
    return G, np.array(list(G.nodes))


def network_stats(zone_path: str, clat: float, clon: float) -> dict | None:
    """How connected is the road network in this window? Used to diagnose unreachable facilities."""
    bbox = (clon - WINDOW_DEG, clat - WINDOW_DEG, clon + WINDOW_DEG, clat + WINDOW_DEG)
    g = gpd.read_file(zone_path, bbox=bbox, engine="pyogrio")
    lines = []
    for geom, fc in zip(g.geometry, g["fclass"] if "fclass" in g.columns else [""] * len(g)):
        if geom is None or fc in SKIP:
            continue
        for ln in (geom.geoms if geom.geom_type == "MultiLineString" else [geom]):
            xy = np.asarray(ln.coords)[:, :2]
            if len(xy) >= 2:
                lines.append(xy)
    if not lines:
        return None

    def stats(segments):
        G = nx.Graph()
        for xy in segments:
            a = (round(float(xy[0, 1]), 5), round(float(xy[0, 0]), 5))
            b = (round(float(xy[-1, 1]), 5), round(float(xy[-1, 0]), 5))
            if a != b:
                G.add_edge(a, b)
        sizes = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
        return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "components": len(sizes),
                "largest_component_share": round(sizes[0] / G.number_of_nodes(), 3) if sizes else 0.0}

    return {"road_lines": len(lines),
            "endpoints_only": stats(lines),
            "split_at_junctions": stats([xy for _, xy, _ in road_graph.split_at_junctions(lines)])}


def _snap(nodes, lat, lon):
    d = haversine_km(lat, lon, nodes[:, 0], nodes[:, 1])
    i = int(np.argmin(d))
    return (float(nodes[i, 0]), float(nodes[i, 1])), float(d[i])


def _path_info(G, route):
    km, coords = 0.0, []
    for u, v in zip(route[:-1], route[1:]):
        e = G[u][v]
        pts = e["xy"] if e["start"] == u else e["xy"][::-1]
        coords.extend(pts.tolist() if not coords else pts[1:].tolist())
        km += e["km"]
    return km, coords


def _edge_table(G):
    tab = G.graph.get("edge_table")
    if tab is None:
        us, vs, mids, lens, polys = [], [], [], [], []
        for u, v, e in G.edges(data=True):
            xy = e["xy"]
            us.append(u)
            vs.append(v)
            mids.append(xy[len(xy) // 2])
            lens.append(e["km"])
            polys.append(xy)
        tab = {"u": us, "v": vs, "mid": np.array(mids).reshape(-1, 2), "len": np.array(lens), "xy": polys}
        G.graph["edge_table"] = tab
    return tab


def blocked_edges(G, areas) -> set:
    """Edges of G that pass through any reported blocked area (circle: lat, lon, radius_km)."""
    tab = _edge_table(G)
    blocked = set()
    if not len(tab["u"]):
        return blocked
    for a in areas:
        d = haversine_km(a["lat"], a["lon"], tab["mid"][:, 0], tab["mid"][:, 1])
        for i in np.flatnonzero(d <= a["radius_km"] + tab["len"] + 0.05):
            if road_graph.min_distance_km(tab["xy"][i], a["lat"], a["lon"]) <= a["radius_km"]:
                blocked.add((tab["u"][i], tab["v"][i]))
                blocked.add((tab["v"][i], tab["u"][i]))
    return blocked


# ---------------------------------------------------------------- public API
def district_origin(name: str, state: str | None = None):
    t = pd.read_csv(HAZ / "all_hazards_long.csv", usecols=["district", "state_name", "lat", "lon"]).drop_duplicates()
    r = t[t.district.str.lower() == name.lower()]
    if state:
        s = r[r.state_name.str.lower() == state.lower()]
        r = s if not s.empty else r
    if r.empty:
        raise KeyError(f"District not found: {name}")
    return float(r.iloc[0].lat), float(r.iloc[0].lon)


def _reach(fac, nodes, dist, o_off, diag=None, allow_hop=True):
    """Rank facilities by travel time over `dist` (node -> minutes). Counts why facilities were dropped."""
    comp = None
    rows = []
    for _, r in fac.iterrows():
        n, d = _snap(nodes, r.lat, r.lon)
        if d > MAX_SNAP_KM:
            if diag is not None:
                diag["no_road_within_5km"] += 1
            continue
        if n not in dist:
            if not allow_hop:
                if diag is not None:
                    diag["cut_off"] += 1
                continue
            if comp is None:
                comp = np.array(list(dist))
            n, d = _snap(comp, r.lat, r.lon)
            if d > FALLBACK_SNAP_KM:
                if diag is not None:
                    diag["disconnected_from_origin_network"] += 1
                continue
        rows.append((dist[n] + (o_off + d) / OFFROAD_KMH * 60.0, n, d, r))
    rows.sort(key=lambda x: x[0])
    return rows


def _item(G, o_node, n, eta, d, r, o_off, with_path):
    route = nx.shortest_path(G, o_node, n, weight="w")
    km, coords = _path_info(G, route)
    item = {"name": r["name"], "lat": float(r.lat), "lon": float(r.lon),
            "straight_km": round(float(r.straight_km), 2), "road_km": round(km + o_off + d, 2),
            "eta_min": round(eta, 1)}
    for extra in ("phone", "address"):
        if extra in r.index and pd.notna(r[extra]):
            item[extra] = str(r[extra])
    if with_path:
        item["path"] = coords
    return item


def _alternatives(G, o_node, n, count, o_off, d):
    """The next-best routes to the same facility (Yen's algorithm), as extra minutes over the best route."""
    out, best = [], None
    try:
        for i, route in enumerate(nx.shortest_simple_paths(G, o_node, n, weight="w")):
            km, _ = _path_info(G, route)
            minutes = sum(G[u][v]["w"] for u, v in zip(route[:-1], route[1:])) + (o_off + d) / OFFROAD_KMH * 60.0
            if best is None:
                best = minutes
                continue
            out.append({"rank": i + 1, "road_km": round(km + o_off + d, 2), "eta_min": round(minutes, 1),
                        "extra_min": round(minutes - best, 1)})
            if len(out) >= count:
                break
    except nx.NetworkXNoPath:
        pass
    return out


def nearby(lat: float, lon: float, kind: str = "hospital", k: int = 5,
           radius_km: float | None = None, with_path: bool = False,
           blocked: list | None = None, alternatives: int = 0):
    """Nearest facilities by road travel time.

    blocked: reported closures [{"lat", "lon", "radius_km", "reason"}]. When given, the answer also includes
    `results_with_blocks` (best facilities that can still be reached) and `newly_unreachable`.
    alternatives: how many next-best routes to add to the best facility (0 to 2).
    """
    radius_km = radius_km or RADIUS.get(kind, 50.0)
    fac = load_facilities(kind).copy()
    fac["straight_km"] = haversine_km(lat, lon, fac.lat.values, fac.lon.values)
    fac = fac[fac.straight_km <= radius_km].nsmallest(max(k * 3, 10), "straight_km")
    result = {"origin": {"lat": lat, "lon": lon}, "kind": kind, "routing": "none",
              "note": "", "results": []}
    if fac.empty:
        result["note"] = f"No {kind.replace('_', ' ')} within {radius_km:.0f} km."
        return result

    G = nodes = o_node = None
    o_off = 0.0
    clat, clon = round(lat * 2) / 2, round(lon * 2) / 2
    for zone in _candidate_zones(lat, lon):
        built = _graph(zone, clat, clon)
        if built is None:
            continue
        G_, nodes_ = built
        n, d = _snap(nodes_, lat, lon)
        if d <= MAX_SNAP_KM:
            G, nodes, o_node, o_off = G_, nodes_, n, d
            break

    if G is None:
        result["note"] = "No road network found near the origin; showing straight-line distances only."
        for _, r in fac.head(k).iterrows():
            result["results"].append({"name": r["name"], "lat": r.lat, "lon": r.lon,
                                      "straight_km": round(r.straight_km, 2), "road_km": None, "eta_min": None})
        return result

    diag = {"candidates": int(len(fac)), "reachable": 0, "no_road_within_5km": 0,
            "disconnected_from_origin_network": 0, "cut_off": 0}
    dist = nx.single_source_dijkstra_path_length(G, o_node, weight="w")
    rows = _reach(fac, nodes, dist, o_off, diag)
    diag["reachable"] = len(rows)
    result["diagnostics"] = diag

    for eta, n, d, r in rows[:k]:
        result["results"].append(_item(G, o_node, n, eta, d, r, o_off, with_path))
    if rows and alternatives > 0:
        eta, n, d, r = rows[0]
        result["results"][0]["alternatives"] = _alternatives(G, o_node, n, min(alternatives, 2), o_off, d)
    result["routing"] = "road_network"
    if not rows:
        result["note"] = "Facilities found but none reachable on the road network."

    if blocked:
        cut = blocked_edges(G, blocked)
        H = nx.subgraph_view(G, filter_edge=lambda u, v: (u, v) not in cut)
        dist_b = nx.single_source_dijkstra_path_length(H, o_node, weight="w")
        diag_b = {"candidates": int(len(fac)), "reachable": 0, "no_road_within_5km": 0,
                  "disconnected_from_origin_network": 0, "cut_off": 0}
        rows_b = _reach(fac, nodes, dist_b, o_off, diag_b, allow_hop=False)
        diag_b["reachable"] = len(rows_b)
        result["results_with_blocks"] = [_item(H, o_node, n, eta, d, r, o_off, with_path) for eta, n, d, r in rows_b[:k]]
        if rows_b and alternatives > 0:
            eta, n, d, r = rows_b[0]
            result["results_with_blocks"][0]["alternatives"] = _alternatives(H, o_node, n, min(alternatives, 2), o_off, d)
        still = {x["name"] for x in result["results_with_blocks"]}
        result["newly_unreachable"] = [x["name"] for x in result["results"] if x["name"] not in still]
        result["blocked"] = {
            "areas": blocked, "road_segments_closed": len(cut) // 2, "diagnostics": diag_b,
            "source": "user_reported",
            "note": "Closures are those supplied in the request. The system does not detect or guess road conditions.",
        }
    return result
