"""Copy the ingested live data (data_sources, ingestion_runs, live_observations) from the old SQLite file to Postgres.

  python -m scripts.copy_sqlite_to_postgres --sqlite rescuemesh.db            # dry run: counts only
  python -m scripts.copy_sqlite_to_postgres --sqlite rescuemesh.db --apply    # copies into DATABASE_URL

Safe to repeat: rows keep their ids and a row that already exists is skipped. Users, recommendations and the
audit log are NOT copied (the old users had retired roles; the old audit entries belong to the old database).
The SQLite file is opened read-only.
"""
import argparse
import sys
from pathlib import Path

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.dialects import postgresql, sqlite

from backend.app.models_live import DataSource, IngestionRun, LiveObservation

TABLES = (DataSource, IngestionRun, LiveObservation)    # parents first
CHUNK = 1000


def _insert(engine, table):
    return (postgresql.insert if engine.dialect.name == "postgresql" else sqlite.insert)(table)


def _ids(engine, table) -> set:
    with engine.connect() as c:
        return set(c.execute(select(table.c.id)).scalars())


def copy_tables(src_engine, dst_engine, apply: bool) -> list[dict]:
    for model in TABLES:                       # refuse before copying anything
        foreign = _ids(dst_engine, model.__table__) - _ids(src_engine, model.__table__)
        if foreign:
            raise RuntimeError(f"{model.__tablename__}: the target already holds {len(foreign)} row(s) that are not in the "
                               "source; copying could mix two different histories. Nothing was copied.")
    report = []
    for model in TABLES:
        table = model.__table__
        with src_engine.connect() as src:
            total = src.execute(select(func.count()).select_from(table)).scalar()
        with dst_engine.connect() as dst:
            before = dst.execute(select(func.count()).select_from(table)).scalar()
        entry = {"table": table.name, "source_rows": total, "target_before": before}
        if apply:
            with src_engine.connect() as src, dst_engine.begin() as dst:
                result = src.execution_options(stream_results=True).execute(select(table).order_by(table.c.id))
                while True:
                    rows = result.mappings().fetchmany(CHUNK)
                    if not rows:
                        break
                    dst.execute(_insert(dst_engine, table).on_conflict_do_nothing(), [dict(r) for r in rows])
                if dst_engine.dialect.name == "postgresql":
                    dst.execute(text(f"select setval(pg_get_serial_sequence('{table.name}', 'id'), "
                                     f"greatest((select coalesce(max(id), 1) from {table.name}), 1))"))
            with dst_engine.connect() as dst:
                entry["target_after"] = dst.execute(select(func.count()).select_from(table)).scalar()
        report.append(entry)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", required=True, type=Path)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    if not args.sqlite.is_file():
        sys.exit(f"SQLite file not found: {args.sqlite}")
    src = create_engine(f"sqlite:///file:{args.sqlite.resolve().as_posix()}?mode=ro&uri=true")
    from backend.app.database import engine as dst
    if dst.dialect.name != "postgresql":
        sys.exit("DATABASE_URL does not point at PostgreSQL; refusing to copy.")
    try:
        report = copy_tables(src, dst, args.apply)
    except RuntimeError as exc:
        sys.exit(str(exc))
    for r in report:
        after = f" -> {r['target_after']} after" if "target_after" in r else ""
        print(f"{r['table']:<18} source {r['source_rows']:>7} | target before {r['target_before']:>7}{after}")
    if not args.apply:
        print("Dry run only. Add --apply to copy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
