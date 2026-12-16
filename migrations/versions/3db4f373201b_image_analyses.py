"""Image analyses: one row per model run, with the model file hash that produced it.

Revision ID: 3db4f373201b
Revises: 7410cd70dc0c
Create Date: 2026-12-13 13:14:46.170096

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '3db4f373201b'
down_revision: Union[str, Sequence[str], None] = '7410cd70dc0c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('image_analyses',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('image_id', sa.Integer(), nullable=False),
    sa.Column('created_by', sa.Integer(), nullable=False),
    sa.Column('model_name', sa.String(length=100), nullable=False),
    sa.Column('model_sha256', sa.String(length=64), nullable=False),
    sa.Column('decision_threshold', sa.Float(), nullable=False),
    sa.Column('uncertain_margin', sa.Float(), nullable=False),
    sa.Column('result', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['created_by'], ['users.id'], ),
    sa.ForeignKeyConstraint(['image_id'], ['image_assets.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_image_analyses_created_by'), 'image_analyses', ['created_by'], unique=False)
    op.create_index('ix_image_analyses_image_created_at', 'image_analyses', ['image_id', 'created_at'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_image_analyses_image_created_at', table_name='image_analyses')
    op.drop_index(op.f('ix_image_analyses_created_by'), table_name='image_analyses')
    op.drop_table('image_analyses')
