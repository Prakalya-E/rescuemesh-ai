"""Runs scripts/e2e_postgres_smoke.py on a throwaway, freshly migrated PostgreSQL database.
Skipped unless TEST_POSTGRES_URL is set (same variable as test_postgres_schema.py)."""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

ADMIN_URL = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="TEST_POSTGRES_URL not set")
ROOT = Path(__file__).resolve().parents[1]


def test_whole_workflow_on_postgres():
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    name = "rescuemesh_e2e_" + uuid.uuid4().hex[:10]
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        url = make_url(ADMIN_URL).set(database=name).render_as_string(hide_password=False)
        env = dict(os.environ, DATABASE_URL=url, SECRET_KEY=os.environ.get("SECRET_KEY", "x" * 40))
        up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert up.returncode == 0, up.stdout + up.stderr
        run = subprocess.run([sys.executable, "-m", "scripts.e2e_postgres_smoke"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert run.returncode == 0 and "E2E OK" in run.stdout, run.stdout[-3000:] + run.stderr[-3000:]
    finally:
        with admin.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()
