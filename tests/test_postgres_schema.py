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
