"""Hardening: pgvector extension, role/status/decision constraints, audit indexes, append-only audit log.

Revision ID: f6c7c3923f2f
Revises: e6050edd1fc9

PostgreSQL only. SQLite is used for tests through Base.metadata.create_all and cannot ALTER constraints.
This migration fails (rather than silently skipping) if existing rows violate a new constraint:
for example users with a role outside coordinator / field_worker / viewer / auditor.
"""
from alembic import op
import sqlalchemy as sa

revision = "f6c7c3923f2f"
down_revision = "e6050edd1fc9"
branch_labels = None
depends_on = None

ROLES = "'coordinator', 'field_worker', 'viewer', 'auditor'"

APPEND_ONLY_FUNCTION = """
CREATE OR REPLACE FUNCTION audit_log_block_changes() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only (% blocked)', TG_OP;
END;
$$ LANGUAGE plpgsql
"""


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("This migration targets PostgreSQL. Use create_all for SQLite test databases.")

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # users
    op.add_column("users", sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False))
    op.add_column("users", sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_check_constraint("ck_users_role", "users", f"role IN ({ROLES})")

    # recommendations
    op.add_column("recommendations", sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("recommendations", sa.Column("decision_reason", sa.Text(), nullable=True))
    op.create_check_constraint(
        "ck_recommendations_status", "recommendations", "status IN ('pending', 'approved', 'rejected')"
    )
    # NOT VALID: enforced for every new or changed row, but rows decided before decided_at existed are left alone
    # (their real decision time is unknown and is deliberately not invented).
    op.create_check_constraint(
        "ck_recommendations_decision_consistent",
        "recommendations",
        "(status = 'pending' AND decided_by IS NULL AND decided_at IS NULL) OR "
        "(status <> 'pending' AND decided_by IS NOT NULL AND decided_at IS NOT NULL)",
        postgresql_not_valid=True,
    )
    op.create_index("ix_recommendations_status_created_at", "recommendations", ["status", "created_at"])

    # audit log: indexes + append-only
    op.create_index("ix_audit_log_at", "audit_log", ["at"])
    op.create_index("ix_audit_log_user_id", "audit_log", ["user_id"])
    op.create_index("ix_audit_log_event_at", "audit_log", ["event", "at"])
    op.execute(APPEND_ONLY_FUNCTION)
    op.execute(
        "CREATE TRIGGER audit_log_no_update_delete BEFORE UPDATE OR DELETE ON audit_log "
        "FOR EACH ROW EXECUTE FUNCTION audit_log_block_changes()"
    )
    op.execute(
        "CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log "
        "FOR EACH STATEMENT EXECUTE FUNCTION audit_log_block_changes()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_truncate ON audit_log")
    op.execute("DROP TRIGGER IF EXISTS audit_log_no_update_delete ON audit_log")
    op.execute("DROP FUNCTION IF EXISTS audit_log_block_changes()")
    op.drop_index("ix_audit_log_event_at", table_name="audit_log")
    op.drop_index("ix_audit_log_user_id", table_name="audit_log")
    op.drop_index("ix_audit_log_at", table_name="audit_log")
    op.drop_index("ix_recommendations_status_created_at", table_name="recommendations")
    op.drop_constraint("ck_recommendations_decision_consistent", "recommendations", type_="check")
    op.drop_constraint("ck_recommendations_status", "recommendations", type_="check")
    op.drop_column("recommendations", "decision_reason")
    op.drop_column("recommendations", "decided_at")
    op.drop_constraint("ck_users_role", "users", type_="check")
    op.drop_column("users", "created_at")
    op.drop_column("users", "is_active")
    # The vector extension is left installed on downgrade: later migrations may depend on it.
