"""Routing fixes: junction splitting, blocked areas, alternative routes, diagnostics. Synthetic roads near Delhi."""
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import User
from backend.app.roles import VIEWER
from backend.app.security import pwd
from backend.app.services import geo, road_graph


def write_roads(path, lines, fclass="primary"):
    rows = [{"fclass": fclass, "maxspeed": 0, "geometry": LineString(ln)} for ln in lines]
    gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_file(path, driver="GeoJSON")
    return str(path)


# ---- road_graph ----
def test_line_is_cut_where_another_line_joins_its_middle():
    a = np.array([(77.00, 28.0), (77.01, 28.0), (77.02, 28.0)])
    b = np.array([(77.01, 28.0), (77.01, 28.01)])
    parts = road_graph.split_at_junctions([a, b])
    assert sorted((src, len(xy)) for src, xy, _ in parts) == [(0, 2), (0, 2), (1, 2)]
    assert sum(km for src, _, km in parts if src == 0) == pytest.approx(2 * 0.98, rel=0.02)   # length preserved


def test_lines_that_share_nothing_are_left_whole():
    a = np.array([(77.0, 28.0), (77.005, 28.0), (77.01, 28.0)])
    b = np.array([(77.0, 28.1), (77.01, 28.1)])
    assert [len(xy) for _, xy, _ in road_graph.split_at_junctions([a, b])] == [3, 2]


def test_distance_to_a_long_straight_edge_uses_the_segment_not_the_vertices():
    edge = np.array([(28.0, 77.00), (28.0, 77.05)])             # lat, lon; about 4.9 km long, no vertex near the middle
    assert road_graph.min_distance_km(edge, 28.003, 77.025) == pytest.approx(0.33, abs=0.05)


# ---- graph connectivity: the case the old end-points-only graph got wrong ----
def test_side_street_joining_mid_road_is_connected(tmp_path):
    path = write_roads(tmp_path / "t.geojson", [
        [(77.00, 28.0), (77.01, 28.0), (77.02, 28.0)],          # main road with a vertex mid-way
        [(77.01, 28.0), (77.01, 28.01)],                        # side street joining at that vertex
    ])
    geo._graph.cache_clear()
    G, nodes = geo._graph(path, 28.0, 77.0)
    assert nx.has_path(G, (28.0, 77.0), (28.01, 77.01))
    assert nx.has_path(G, (28.0, 77.02), (28.01, 77.01))
    assert len(nodes) == 4


# ---- routing with blocks ----
@pytest.fixture()
def ring(tmp_path, monkeypatch):
    """Direct road S-T (about 4.9 km) plus a longer detour S-A-B-T. One hospital at T."""
    S, T, A, B = (77.00, 28.0), (77.05, 28.0), (77.00, 28.02), (77.05, 28.02)
    path = write_roads(tmp_path / "ring.geojson", [[S, T], [S, A], [A, B], [B, T]])
    fac = pd.DataFrame([{"name": "Test Hospital", "lat": 28.0, "lon": 77.05}])
    geo._graph.cache_clear()
    monkeypatch.setattr(geo, "load_facilities", lambda kind: fac)
    monkeypatch.setattr(geo, "_candidate_zones", lambda lat, lon: [path])
    return {"mid_of_direct": (28.0, 77.025)}


def test_baseline_uses_the_direct_road_and_reports_diagnostics(ring):
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20)
    assert r["routing"] == "road_network" and r["results"][0]["road_km"] == pytest.approx(4.9, abs=0.3)
    assert r["diagnostics"]["reachable"] == 1 and r["diagnostics"]["disconnected_from_origin_network"] == 0
    assert "blocked" not in r


def test_closing_the_direct_road_forces_the_detour(ring):
    lat, lon = ring["mid_of_direct"]
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20, blocked=[{"lat": lat, "lon": lon, "radius_km": 0.5}])
    base, detour = r["results"][0], r["results_with_blocks"][0]
    assert detour["eta_min"] > base["eta_min"] and detour["road_km"] == pytest.approx(4.9 + 2 * 2.2, abs=0.6)
    assert r["newly_unreachable"] == [] and r["blocked"]["source"] == "user_reported"
    assert r["blocked"]["road_segments_closed"] == 1


def test_closing_every_route_makes_the_facility_unreachable(ring):
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20, blocked=[{"lat": 28.0, "lon": 77.05, "radius_km": 1.0}])
    assert r["results_with_blocks"] == [] and r["newly_unreachable"] == ["Test Hospital"]


def test_a_closure_far_from_every_road_changes_nothing(ring):
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20, blocked=[{"lat": 28.2, "lon": 77.3, "radius_km": 1.0}])
    assert r["blocked"]["road_segments_closed"] == 0
    assert r["results_with_blocks"][0]["eta_min"] == r["results"][0]["eta_min"]


def test_alternative_routes_are_slower_than_the_best(ring):
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20, alternatives=1)
    alt = r["results"][0]["alternatives"]
    assert len(alt) == 1 and alt[0]["extra_min"] > 0 and alt[0]["road_km"] > r["results"][0]["road_km"]


def test_path_is_returned_as_lat_lon_pairs(ring):
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=20, with_path=True)
    path = r["results"][0]["path"]
    assert path[0] == pytest.approx([28.0, 77.0], abs=1e-4) and path[-1] == pytest.approx([28.0, 77.05], abs=1e-4)


def test_facility_far_from_any_road_is_counted_not_silently_dropped(tmp_path, monkeypatch):
    path = write_roads(tmp_path / "r.geojson", [[(77.0, 28.0), (77.05, 28.0)]])
    fac = pd.DataFrame([{"name": "Remote", "lat": 28.2, "lon": 77.02}])
    geo._graph.cache_clear()
    monkeypatch.setattr(geo, "load_facilities", lambda kind: fac)
    monkeypatch.setattr(geo, "_candidate_zones", lambda lat, lon: [path])
    r = geo.nearby(28.0, 77.0, "hospital", k=1, radius_km=50)
    assert r["results"] == [] and r["diagnostics"]["no_road_within_5km"] == 1 and "none reachable" in r["note"]


# ---- endpoint ----
@pytest.fixture()
def client(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        db.add(User(username="v", password_hash=pwd.hash("Test-pass-123"), role=VIEWER))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    c = TestClient(app)
    token = c.post("/auth/login", data={"username": "v", "password": "Test-pass-123"}).json()["access_token"]
    c.headers["Authorization"] = "Bearer " + token
    yield c
    app.dependency_overrides.clear()


def test_accessibility_endpoint_passes_reported_closures_to_the_engine(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(geo, "nearby", lambda *a, **kw: seen.update(args=a, kw=kw) or {"ok": True})
    body = {"lat": 28.0, "lon": 77.0, "kind": "shelter", "k": 2, "alternatives": 1,
            "blocked": [{"lat": 28.0, "lon": 77.02, "radius_km": 0.5, "reason": "Flooded underpass"}]}
    assert client.post("/geo/accessibility", json=body).json() == {"ok": True}
    assert seen["args"][2] == "shelter" and seen["kw"]["blocked"][0]["reason"] == "Flooded underpass" and seen["kw"]["alternatives"] == 1


@pytest.mark.parametrize("bad", [
    {"lat": 60.0, "lon": 77.0}, {"lat": 28.0, "lon": 77.0, "kind": "airport"}, {"lat": 28.0, "lon": 77.0, "k": 11},
    {"lat": 28.0, "lon": 77.0, "alternatives": 3},
    {"lat": 28.0, "lon": 77.0, "blocked": [{"lat": 28.0, "lon": 77.0, "radius_km": 100}]},
    {"lat": 28.0, "lon": 77.0, "blocked": [{"lat": 28.0, "lon": 77.0, "radius_km": 1}] * 21},
])
def test_accessibility_validates_input(client, bad):
    assert client.post("/geo/accessibility", json=bad).status_code == 422


def test_accessibility_requires_login():
    assert TestClient(app).post("/geo/accessibility", json={"lat": 28.0, "lon": 77.0}).status_code == 401
