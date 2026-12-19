from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.pool import StaticPool

from backend.app.models_live import DataSource, IngestionRun, LiveObservation
from scripts import copy_sqlite_to_postgres as cp

T = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)


def make(url, tmp_path=None):
    eng = create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool) if url == "sqlite://" else create_engine(url)
    for m in cp.TABLES:
        m.__table__.create(eng)
    return eng


@pytest.fixture()
def source(tmp_path):
    eng = make(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as c:
        c.execute(insert(DataSource.__table__), [{"id": 3, "name": "usgs", "provider": "USGS", "hazard": "earthquake", "created_at": T},
                                                 {"id": 7, "name": "firms", "provider": "NASA", "hazard": "wildfire", "created_at": T}])
        c.execute(insert(IngestionRun.__table__), [{"id": 11, "source_id": 3, "started_at": T, "status": "success", "records_fetched": 2}])
        c.execute(insert(LiveObservation.__table__), [
            {"id": 100, "source_id": 3, "run_id": 11, "external_id": "a", "hazard": "earthquake", "event_time": T, "fetched_at": T,
             "latitude": 26.1, "longitude": 91.7, "magnitude": 4.5, "payload": {"raw": [1, 2]}},
            {"id": 205, "source_id": 7, "run_id": None, "external_id": "b", "hazard": "wildfire", "event_time": T, "fetched_at": T,
             "latitude": 13.0, "longitude": 80.2, "magnitude": None, "payload": None}])
    return eng


def counts(eng):
    with eng.connect() as c:
        return [c.execute(select(func.count()).select_from(m.__table__)).scalar() for m in cp.TABLES]


def test_dry_run_reports_and_copies_nothing(source):
    dst = make("sqlite://")
    report = cp.copy_tables(source, dst, apply=False)
    assert [r["source_rows"] for r in report] == [2, 1, 2] and counts(dst) == [0, 0, 0]


def test_apply_keeps_ids_values_and_relationships(source):
    dst = make("sqlite://")
    cp.copy_tables(source, dst, apply=True)
    assert counts(dst) == [2, 1, 2]
    with dst.connect() as c:
        obs = c.execute(select(LiveObservation.__table__).order_by(LiveObservation.id)).mappings().all()
    assert [o["id"] for o in obs] == [100, 205] and obs[0]["payload"] == {"raw": [1, 2]} and obs[0]["magnitude"] == 4.5
    assert obs[0]["source_id"] == 3 and obs[0]["run_id"] == 11 and obs[1]["payload"] is None


def test_running_twice_does_not_duplicate(source):
    dst = make("sqlite://")
    cp.copy_tables(source, dst, apply=True)
    report = cp.copy_tables(source, dst, apply=True)
    assert counts(dst) == [2, 1, 2] and report[2]["target_before"] == 2 and report[2]["target_after"] == 2


def test_target_with_its_own_rows_is_refused_untouched(source):
    dst = make("sqlite://")
    with dst.begin() as c:
        c.execute(insert(DataSource.__table__), [{"id": 99, "name": "other", "provider": "x", "hazard": "flood", "created_at": T}])
    with pytest.raises(RuntimeError, match="not in the source"):
        cp.copy_tables(source, dst, apply=True)
    assert counts(dst) == [1, 0, 0]


def test_main_refuses_a_missing_file_and_a_non_postgres_target(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not found"):
        cp.main(["--sqlite", str(tmp_path / "none.db")])
    (tmp_path / "x.db").write_bytes(b"")
    with pytest.raises(SystemExit, match="PostgreSQL"):
        cp.main(["--sqlite", str(tmp_path / "x.db")])
