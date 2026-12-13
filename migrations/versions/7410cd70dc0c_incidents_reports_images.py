"""Incidents, field reports, image metadata; recommendations can reference an incident.

Revision ID: 7410cd70dc0c
Revises: f6c7c3923f2f
Create Date: 2026-12-13 04:38:12.895227

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7410cd70dc0c'
down_revision: Union[str, Sequence[str], None] = 'f6c7c3923f2f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('incidents',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('title', sa.String(length=200), nullable=False),
    sa.Column('description', sa.Text(), nullable=False),
    sa.Column('hazard', sa.String(length=30), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('district', sa.String(length=100), nullable=True),
    sa.Column('state', sa.String(length=100), nullable=True),
    sa.Column('latitude', sa.Float(), nullable=True),
    sa.Column('longitude', sa.Float(), nullable=True),
    sa.Column('created_by', sa.Integer(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('closed_at', sa.DateTime(timezone=True), nullable=True),
    sa.CheckConstraint("hazard IN ('flood', 'wildfire', 'earthquake', 'cyclone', 'landslide', 'tsunami', 'drought')", name='ck_incidents_hazard'),
    sa.CheckConstraint("status IN ('open', 'monitoring', 'closed')", name='ck_incidents_status'),
    sa.CheckConstraint('(latitude IS NULL) = (longitude IS NULL) AND (latitude IS NULL OR (latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180))', name='ck_incidents_coords'),
    sa.ForeignKeyConstraint(['created_by'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_incidents_created_by'), 'incidents', ['created_by'], unique=False)
    op.create_index('ix_incidents_hazard', 'incidents', ['hazard'], unique=False)
    op.create_index('ix_incidents_status_created_at', 'incidents', ['status', 'created_at'], unique=False)
    op.create_table('image_assets',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('incident_id', sa.Integer(), nullable=False),
    sa.Column('uploaded_by', sa.Integer(), nullable=False),
    sa.Column('original_filename', sa.String(length=255), nullable=False),
    sa.Column('stored_name', sa.String(length=64), nullable=False),
    sa.Column('kind', sa.String(length=10), nullable=False),
    sa.Column('content_type', sa.String(length=50), nullable=False),
    sa.Column('size_bytes', sa.Integer(), nullable=False),
    sa.Column('sha256', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint("kind IN ('tiff', 'png', 'jpeg')", name='ck_image_assets_kind'),
    sa.CheckConstraint('size_bytes > 0', name='ck_image_assets_size'),
    sa.ForeignKeyConstraint(['incident_id'], ['incidents.id'], ),
    sa.ForeignKeyConstraint(['uploaded_by'], ['users.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('incident_id', 'sha256', name='uq_image_assets_incident_sha256'),
    sa.UniqueConstraint('stored_name')
    )
    op.create_index('ix_image_assets_incident_created_at', 'image_assets', ['incident_id', 'created_at'], unique=False)
    op.create_index(op.f('ix_image_assets_uploaded_by'), 'image_assets', ['uploaded_by'], unique=False)
    op.create_table('reports',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('incident_id', sa.Integer(), nullable=False),
    sa.Column('author_id', sa.Integer(), nullable=False),
    sa.Column('body', sa.Text(), nullable=False),
    sa.Column('latitude', sa.Float(), nullable=True),
    sa.Column('longitude', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint('(latitude IS NULL) = (longitude IS NULL) AND (latitude IS NULL OR (latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180))', name='ck_reports_coords'),
    sa.ForeignKeyConstraint(['author_id'], ['users.id'], ),
    sa.ForeignKeyConstraint(['incident_id'], ['incidents.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_reports_author_id'), 'reports', ['author_id'], unique=False)
    op.create_index('ix_reports_incident_created_at', 'reports', ['incident_id', 'created_at'], unique=False)
    op.add_column('recommendations', sa.Column('incident_id', sa.Integer(), nullable=True))
    op.create_index(op.f('ix_recommendations_incident_id'), 'recommendations', ['incident_id'], unique=False)
    op.create_foreign_key('fk_recommendations_incident_id', 'recommendations', 'incidents', ['incident_id'], ['id'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('fk_recommendations_incident_id', 'recommendations', type_='foreignkey')
    op.drop_index(op.f('ix_recommendations_incident_id'), table_name='recommendations')
    op.drop_column('recommendations', 'incident_id')
    op.drop_index('ix_reports_incident_created_at', table_name='reports')
    op.drop_index(op.f('ix_reports_author_id'), table_name='reports')
    op.drop_table('reports')
    op.drop_index(op.f('ix_image_assets_uploaded_by'), table_name='image_assets')
    op.drop_index('ix_image_assets_incident_created_at', table_name='image_assets')
    op.drop_table('image_assets')
    op.drop_index('ix_incidents_status_created_at', table_name='incidents')
    op.drop_index('ix_incidents_hazard', table_name='incidents')
    op.drop_index(op.f('ix_incidents_created_by'), table_name='incidents')
    op.drop_table('incidents')
