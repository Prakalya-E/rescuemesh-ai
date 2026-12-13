from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..audit import audit
from ..database import get_db
from ..models import Incident, Report, User
from ..roles import COORDINATOR, FIELD_WORKER
from ..schemas import Hazard, IncidentCreate, IncidentOut, IncidentStatus, IncidentStatusUpdate, ReportCreate, ReportOut
from ..security import current_user, require_roles

router = APIRouter(prefix="/incidents", tags=["incidents"], dependencies=[Depends(current_user)])


def get_incident_or_404(db: Session, incident_id: int) -> Incident:
    incident = db.get(Incident, incident_id)
    if not incident:
        raise HTTPException(404, "Incident not found")
    return incident


@router.post("", response_model=IncidentOut, status_code=201)
def create_incident(body: IncidentCreate, user: User = Depends(require_roles(COORDINATOR, FIELD_WORKER)), db: Session = Depends(get_db)):
    incident = Incident(**body.model_dump(), created_by=user.id)
    db.add(incident)
    db.flush()
    audit(db, user.id, "incident_created", f"id={incident.id} hazard={incident.hazard}", commit=False)
    db.commit()
    return incident


@router.get("", response_model=list[IncidentOut])
def list_incidents(
    status: IncidentStatus | None = None,
    hazard: Hazard | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    q = select(Incident).order_by(Incident.created_at.desc(), Incident.id.desc())
    if status:
        q = q.where(Incident.status == status)
    if hazard:
        q = q.where(Incident.hazard == hazard)
    return db.scalars(q.limit(limit).offset(offset)).all()


@router.get("/{incident_id}", response_model=IncidentOut)
def get_incident(incident_id: int, db: Session = Depends(get_db)):
    return get_incident_or_404(db, incident_id)


@router.patch("/{incident_id}", response_model=IncidentOut)
def update_status(incident_id: int, body: IncidentStatusUpdate, user: User = Depends(require_roles(COORDINATOR)), db: Session = Depends(get_db)):
    incident = db.get(Incident, incident_id, with_for_update=True)
    if not incident:
        raise HTTPException(404, "Incident not found")
    if body.status != incident.status:
        old = incident.status
        incident.status = body.status
        incident.closed_at = datetime.now(timezone.utc) if body.status == "closed" else None
        audit(db, user.id, "incident_status_changed", f"id={incident.id} {old}->{body.status}", commit=False)
        db.commit()
    return incident


@router.post("/{incident_id}/reports", response_model=ReportOut, status_code=201)
def add_report(incident_id: int, body: ReportCreate, user: User = Depends(require_roles(COORDINATOR, FIELD_WORKER)), db: Session = Depends(get_db)):
    incident = get_incident_or_404(db, incident_id)
    if incident.status == "closed":
        raise HTTPException(409, "Incident is closed")
    report = Report(incident_id=incident.id, author_id=user.id, **body.model_dump())
    db.add(report)
    db.flush()
    audit(db, user.id, "report_added", f"id={report.id} incident={incident.id}", commit=False)
    db.commit()
    return report


@router.get("/{incident_id}/reports", response_model=list[ReportOut])
def list_reports(incident_id: int, limit: int = Query(default=100, ge=1, le=500), offset: int = Query(default=0, ge=0), db: Session = Depends(get_db)):
    get_incident_or_404(db, incident_id)
    q = select(Report).where(Report.incident_id == incident_id).order_by(Report.created_at, Report.id).limit(limit).offset(offset)
    return db.scalars(q).all()
