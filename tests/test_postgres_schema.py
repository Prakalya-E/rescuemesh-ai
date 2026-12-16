"""Runs the real Alembic migrations on a throwaway PostgreSQL database and checks what only Postgres enforces.

Skipped unless TEST_POSTGRES_URL is set to a superuser URL for ANY existing database on the server, e.g.
  postgresql+psycopg://rescue:<password>@localhost:5433/rescuemesh
A new database named rescuemesh_test_<random> is created for the run and dropped afterwards;
the database named in the URL is never modified.
"""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError, IntegrityError

ADMIN_URL = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="TEST_POSTGRES_URL not set")
ROOT = Path(__file__).resolve().parents[1]


def alembic(url, *args):
    env = dict(os.environ, DATABASE_URL=url.render_as_string(hide_password=False),
               SECRET_KEY=os.environ.get("SECRET_KEY", "x" * 40))
    return subprocess.run([sys.executable, "-m", "alembic", *args], cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def pg():
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    name = "rescuemesh_test_" + uuid.uuid4().hex[:10]
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(ADMIN_URL).set(database=name)
    done = alembic(url, "upgrade", "head")
    assert done.returncode == 0, done.stdout + done.stderr
    engine = create_engine(url)
    yield engine, url
    engine.dispose()
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def test_migrations_match_the_models(pg):
    _, url = pg
    done = alembic(url, "check")
    assert done.returncode == 0, done.stdout + done.stderr


def test_pgvector_extension_is_enabled_and_usable(pg):
    engine, _ = pg
    with engine.begin() as c:
        assert c.execute(text("select count(*) from pg_extension where extname='vector'")).scalar() == 1
        c.execute(text("create temp table t (id int, e vector(3))"))
        c.execute(text("insert into t values (1,'[1,0,0]'),(2,'[0,1,0]'),(3,'[0.9,0.1,0]')"))
        nearest = c.execute(text("select id from t order by e <=> '[1,0,0]' limit 2")).scalars().all()
    assert nearest == [1, 3]


def test_role_constraint(pg):
    engine, _ = pg
    with engine.begin() as c:
        c.execute(text("insert into users (username, password_hash, role) values ('ok', 'h', 'coordinator')"))
    with pytest.raises(IntegrityError):
        with engine.begin() as c:
            c.execute(text("insert into users (username, password_hash, role) values ('bad', 'h', 'admin')"))


def test_recommendation_status_and_decision_constraints(pg):
    engine, _ = pg
    base = ("insert into recommendations (district, state, risk_level, action, hazard, status, created_by, "
            "decided_by, decided_at, created_at) select 'd','s','high','a','flood', {vals}, now() from users where username='ok'")
    ok = [
        "'pending', id, NULL, NULL",
        "'approved', id, id, now()",
    ]
    bad = [
        "'maybe', id, NULL, NULL",         # unknown status
        "'approved', id, NULL, NULL",      # approved with nobody deciding
        "'pending', id, id, now()",        # pending but already decided
    ]
    for vals in ok:
        with engine.begin() as c:
            c.execute(text(base.format(vals=vals)))
    for vals in bad:
        with pytest.raises(IntegrityError):
            with engine.begin() as c:
                c.execute(text(base.format(vals=vals)))


def test_audit_log_is_append_only(pg):
    engine, _ = pg
    with engine.begin() as c:
        c.execute(text("insert into audit_log (event, detail, at) values ('probe', 'x', now())"))
    for statement in ("update audit_log set detail = 'tampered'", "delete from audit_log", "truncate audit_log"):
        with pytest.raises(DBAPIError, match="append-only"):
            with engine.begin() as c:
                c.execute(text(statement))
    with engine.begin() as c:
        assert c.execute(text("select detail from audit_log where event='probe'")).scalar() == "x"


def test_audit_and_status_indexes_exist(pg):
    engine, _ = pg
    with engine.begin() as c:
        names = set(c.execute(text("select indexname from pg_indexes where schemaname='public'")).scalars())
    assert {"ix_audit_log_at", "ix_audit_log_user_id", "ix_audit_log_event_at",
            "ix_recommendations_status_created_at"} <= names


def test_downgrade_and_upgrade_again(pg):
    _, url = pg
    down = alembic(url, "downgrade", "e6050edd1fc9")
    assert down.returncode == 0, down.stdout + down.stderr
    up = alembic(url, "upgrade", "head")          # rows decided earlier have lost decided_at: must still upgrade
    assert up.returncode == 0, up.stdout + up.stderr
    engine, _ = pg
    with pytest.raises(IntegrityError):           # ...but the rule still applies to anything new
        with engine.begin() as c:
            c.execute(text("insert into recommendations (district, state, risk_level, action, hazard, status, created_by, "
                           "created_at) select 'd','s','high','a','flood','approved', id, now() from users limit 1"))


def test_incident_report_and_image_constraints(pg):
    engine, _ = pg
    with engine.begin() as c:
        uid = c.execute(text("select id from users where username='ok'")).scalar()
        iid = c.execute(text("insert into incidents (title, hazard, status, created_by, created_at, description) "
                             "values ('t','flood','open',:u, now(), '') returning id"), {"u": uid}).scalar()
        c.execute(text("insert into image_assets (incident_id, uploaded_by, original_filename, stored_name, kind, "
                       "content_type, size_bytes, sha256, created_at) values (:i,:u,'a.tif','s1.tif','tiff','image/tiff',10,'h1',now())"),
                  {"i": iid, "u": uid})
    bad_incidents = [
        "insert into incidents (title, hazard, status, created_by, created_at, description) values ('t','meteor','open',{u}, now(), '')",
        "insert into incidents (title, hazard, status, created_by, created_at, description) values ('t','flood','paused',{u}, now(), '')",
        "insert into incidents (title, hazard, status, latitude, created_by, created_at, description) values ('t','flood','open',10,{u}, now(), '')",
        "insert into incidents (title, hazard, status, latitude, longitude, created_by, created_at, description) values ('t','flood','open',95,10,{u}, now(), '')",
    ]
    for sql in bad_incidents:
        with pytest.raises(IntegrityError):
            with engine.begin() as c:
                c.execute(text(sql.format(u=uid)))
    for sql in (
        "insert into image_assets (incident_id, uploaded_by, original_filename, stored_name, kind, content_type, size_bytes, sha256, created_at) values ({i},{u},'b.tif','s2.tif','tiff','image/tiff',10,'h1',now())",   # same hash, same incident
        "insert into image_assets (incident_id, uploaded_by, original_filename, stored_name, kind, content_type, size_bytes, sha256, created_at) values ({i},{u},'b.tif','s3.tif','gif','image/gif',10,'h2',now())",      # unknown kind
        "insert into image_assets (incident_id, uploaded_by, original_filename, stored_name, kind, content_type, size_bytes, sha256, created_at) values ({i},{u},'b.tif','s4.tif','tiff','image/tiff',0,'h3',now())",     # empty file
        "insert into reports (incident_id, author_id, body, latitude, created_at) values ({i},{u},'x',10,now())",                                                                                                    # lone latitude
        "insert into recommendations (district, state, risk_level, action, hazard, status, created_by, incident_id, created_at) values ('d','s','high','a','flood','pending',{u},999999,now())",                   # no such incident
    ):
        with pytest.raises(IntegrityError):
            with engine.begin() as c:
                c.execute(text(sql.format(i=iid, u=uid)))


def test_full_downgrade_to_the_first_migration_and_back(pg):
    _, url = pg
    for target in ("e6050edd1fc9", "head"):
        done = alembic(url, "downgrade" if target != "head" else "upgrade", target)
        assert done.returncode == 0, done.stdout + done.stderr
    assert alembic(url, "check").returncode == 0


def test_analysis_result_is_stored_as_queryable_jsonb(pg):
    engine, _ = pg
    with engine.begin() as c:
        # own data: earlier tests may have emptied the tables (the full-downgrade test does)
        uid = c.execute(text("insert into users (username, password_hash, role) values ('jsonb-user','h','viewer') returning id")).scalar()
        iid = c.execute(text("insert into incidents (title, hazard, status, created_by, created_at, description) "
                             "values ('t','flood','open',:u, now(), '') returning id"), {"u": uid}).scalar()
        img = c.execute(text("insert into image_assets (incident_id, uploaded_by, original_filename, stored_name, kind, "
                             "content_type, size_bytes, sha256, created_at) values (:i,:u,'a.tif','j1.tif','tiff','image/tiff',10,'hj',now()) returning id"),
                        {"i": iid, "u": uid}).scalar()
        c.execute(text("insert into image_analyses (image_id, created_by, model_name, model_sha256, decision_threshold, "
                       "uncertain_margin, result, created_at) values (:i,:u,'m','abc',0.4,0.25, cast(:r as jsonb), now())"),
                  {"i": img, "u": uid, "r": '{"water_area_km2": 1.5, "warnings": ["w"]}'})
        got = c.execute(text("select result->>'water_area_km2', jsonb_typeof(result->'warnings') from image_analyses")).one()
    assert got == ("1.5", "array")
    with pytest.raises(IntegrityError):                              # an analysis must point at a real image
        with engine.begin() as c:
            c.execute(text("insert into image_analyses (image_id, created_by, model_name, model_sha256, decision_threshold, "
                           "uncertain_margin, result, created_at) values (999999,:u,'m','abc',0.4,0.25,'{}',now())"), {"u": uid})
