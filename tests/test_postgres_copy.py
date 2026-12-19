"""The SQLite -> PostgreSQL copy on a real PostgreSQL (sequence reset, JSONB, repeat runs).
Skipped unless TEST_POSTGRES_URL is set."""
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, insert, select, text
from sqlalchemy.engine import make_url

from backend.app.models_live import DataSource, IngestionRun, LiveObservation
from scripts import copy_sqlite_to_postgres as cp

ADMIN_URL = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="TEST_POSTGRES_URL not set")
ROOT = Path(__file__).resolve().parents[1]
T = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)


@pytest.fixture()
def pg():
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    name = "rescuemesh_copy_" + uuid.uuid4().hex[:10]
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(ADMIN_URL).set(database=name)
    env = dict(os.environ, DATABASE_URL=url.render_as_string(hide_password=False), SECRET_KEY=os.environ.get("SECRET_KEY", "x" * 40))
    done = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    engine = create_engine(url)
    yield engine
    engine.dispose()
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture()
def source(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    for m in cp.TABLES:
        m.__table__.create(eng)
    with eng.begin() as c:
        c.execute(insert(DataSource.__table__), [{"id": 3, "name": "usgs", "provider": "USGS", "hazard": "earthquake", "created_at": T}])
        c.execute(insert(IngestionRun.__table__), [{"id": 11, "source_id": 3, "started_at": T, "status": "success"}])
        c.execute(insert(LiveObservation.__table__), [
            {"id": 100, "source_id": 3, "run_id": 11, "external_id": "a", "hazard": "earthquake", "event_time": T, "fetched_at": T,
             "latitude": 26.1, "longitude": 91.7, "magnitude": 4.5, "payload": {"raw": [1, 2], "nested": {"k": "v"}}},
            {"id": 205, "source_id": 3, "run_id": None, "external_id": "b", "hazard": "earthquake", "event_time": T, "fetched_at": T,
             "latitude": 13.0, "longitude": 80.2, "magnitude": None, "payload": None}])
    return eng


def test_copy_preserves_rows_json_and_advances_the_id_sequences(pg, source):
    cp.copy_tables(source, pg, apply=True)
    with pg.begin() as c:
        assert c.execute(select(func.count()).select_from(LiveObservation.__table__)).scalar() == 2
        assert c.execute(text("select payload->'nested'->>'k' from live_observations where id=100")).scalar() == "v"
        assert c.execute(text("select event_time at time zone 'UTC' from live_observations where id=100")).scalar() == datetime(2026, 11, 1, 10, 0)
        # new rows created after the copy must get ids above every copied id
        c.execute(text("insert into data_sources (name, provider, hazard, base_url, requires_key, license_note, enabled, stale_after_minutes, created_at) values ('new', 'p', 'flood', '', false, '', true, 180, now())"))
        c.execute(text("insert into live_observations (source_id, external_id, hazard, event_time, fetched_at, latitude, longitude) "
                       "values (3, 'z', 'earthquake', now(), now(), 1, 1)"))
        assert c.execute(text("select id from data_sources where name='new'")).scalar() > 3
        assert c.execute(text("select id from live_observations where external_id='z'")).scalar() > 205


def test_repeat_copy_changes_nothing_and_a_foreign_row_blocks_it(pg, source):
    cp.copy_tables(source, pg, apply=True)
    report = cp.copy_tables(source, pg, apply=True)
    assert [r["target_after"] for r in report] == [1, 1, 2]
    with pg.begin() as c:
        c.execute(text("insert into data_sources (name, provider, hazard, base_url, requires_key, license_note, enabled, stale_after_minutes, created_at) values ('mine', 'p', 'flood', '', false, '', true, 180, now())"))
    with pytest.raises(RuntimeError, match="not in the source"):
        cp.copy_tables(source, pg, apply=True)
