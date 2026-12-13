"""Audit trail helper, shared by every router."""
from sqlalchemy.orm import Session

from .models import AuditLog


def audit(db: Session, user_id, event: str, detail: str = "", commit: bool = True):
    """Add an audit entry. Pass commit=False to save it in the SAME transaction as the action it records."""
    db.add(AuditLog(user_id=user_id, event=event, detail=detail))
    if commit:
        db.commit()
