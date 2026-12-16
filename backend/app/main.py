
import hashlib
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .audit import audit
from .models import AuditLog, Incident, Recommendation, User
from .schemas import AuditOut, DecisionIn, MeOut, PasswordChange, RecIn, RecommendationOut
from .roles import COORDINATOR, AUDITOR
from .security import pwd, make_token, current_user, require_roles
from .routers import hazards, geo, live, risk, users, incidents, images, vision


_DUMMY_HASH = None


def _dummy_hash() -> str:
    """Hashed once, so unknown usernames cost the same time as wrong passwords."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = pwd.hash("not-a-real-password")
    return _DUMMY_HASH


def _username_tag(username: str) -> str:
    """Short hash of the typed username: lets us count attempts without storing what was typed
    (people sometimes type their password into the username box)."""
    return hashlib.sha256(username.strip().lower().encode()).hexdigest()[:12]


app = FastAPI(title="RescueMesh AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in settings.CORS_ORIGINS.split(",")
        if o.strip()
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"]
)

app.include_router(hazards.router)
app.include_router(geo.router)
app.include_router(live.router)
app.include_router(risk.router)
app.include_router(users.router)
app.include_router(incidents.router)
app.include_router(images.router)
app.include_router(vision.router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/login")
def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    tag = _username_tag(form.username)
    window_start = datetime.now(timezone.utc) - timedelta(minutes=settings.LOGIN_WINDOW_MINUTES)
    recent_failures = db.scalar(
        select(func.count()).select_from(AuditLog).where(
            AuditLog.event == "login_failed",
            AuditLog.detail.like(f"user_tag={tag}%"),
            AuditLog.at >= window_start,
        )
    )

    if recent_failures >= settings.LOGIN_MAX_FAILURES:
        audit(db, None, "login_blocked", f"user_tag={tag}")
        raise HTTPException(
            429,
            "Too many failed logins. Try again later.",
            headers={"Retry-After": str(settings.LOGIN_WINDOW_MINUTES * 60)},
        )

    user = db.scalar(
        select(User).where(User.username == form.username)
    )

    if user and user.is_active:
        password_ok = pwd.verify(form.password, user.password_hash)
    else:
        pwd.verify(form.password, _dummy_hash())
        password_ok = False

    if not password_ok:
        audit(db, None, "login_failed", f"user_tag={tag} length={len(form.username)}")
        raise HTTPException(401, "Wrong username or password")

    audit(db, user.id, "login")

    return {
        "access_token": make_token(user),
        "token_type": "bearer",
        "role": user.role
    }


@app.post("/auth/change-password", status_code=204)
def change_password(
    body: PasswordChange,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    if not pwd.verify(body.current_password, user.password_hash):
        audit(db, user.id, "password_change_failed", "")
        raise HTTPException(401, "Current password is wrong")
    user.password_hash = pwd.hash(body.new_password)
    audit(db, user.id, "password_changed", "", commit=False)
    db.commit()


@app.get("/me", response_model=MeOut)
def me(user: User = Depends(current_user)):
    return {
        "id": user.id,
        "username": user.username,
        "role": user.role
    }


@app.post("/recommendations", response_model=RecommendationOut)
def create_rec(
    body: RecIn,
    user: User = Depends(require_roles(COORDINATOR)),
    db: Session = Depends(get_db)
):
    if body.incident_id is not None and not db.get(Incident, body.incident_id):
        raise HTTPException(404, "Incident not found")

    rec = Recommendation(
        **body.model_dump(),
        created_by=user.id
    )

    db.add(rec)
    db.flush()
    audit(db, user.id, "recommendation_created", f"id={rec.id}", commit=False)
    db.commit()
    db.refresh(rec)

    return rec


@app.get("/recommendations", response_model=list[RecommendationOut])
def list_recs(
    status: str | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(get_db)
):
    q = select(Recommendation).order_by(
        Recommendation.id.desc()
    )

    if status:
        q = q.where(Recommendation.status == status)

    return db.scalars(q).all()


@app.post("/recommendations/{rec_id}/decision", response_model=RecommendationOut)
def decide(
    rec_id: int,
    body: DecisionIn,
    user: User = Depends(require_roles(COORDINATOR)),
    db: Session = Depends(get_db)
):
    rec = db.get(Recommendation, rec_id, with_for_update=True)

    if not rec:
        raise HTTPException(404, "Not found")

    if rec.status != "pending":
        raise HTTPException(409, f"Already {rec.status}")

    if rec.created_by == user.id and not settings.ALLOW_SELF_APPROVAL:
        audit(db, user.id, "recommendation_self_decision_blocked", f"id={rec.id}")
        raise HTTPException(
            403, "A recommendation must be decided by a different coordinator than its creator"
        )

    rec.status = "approved" if body.approve else "rejected"
    rec.decided_by = user.id
    rec.decided_at = datetime.now(timezone.utc)
    rec.decision_reason = body.reason

    audit(db, user.id, f"recommendation_{rec.status}", f"id={rec.id}", commit=False)
    db.commit()

    return rec


@app.get("/audit", response_model=list[AuditOut])
def get_audit(
    user: User = Depends(require_roles(COORDINATOR, AUDITOR)),
    db: Session = Depends(get_db)
):
    return db.scalars(
        select(AuditLog).order_by(AuditLog.id.desc()).limit(200)
    ).all()


@app.get("/ready")
def ready(db: Session = Depends(get_db)):
    """Readiness: can this instance serve requests?"""

    from fastapi.responses import JSONResponse
    from sqlalchemy import text
    from .routers.hazards import OUT

    checks = {}

    try:
        db.execute(text("select 1"))
        checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {type(e).__name__}"

    checks["hazard_tables"] = (
        "ok" if (OUT / "all_hazards_long.csv").exists()
        else "missing"
    )

    ok = (
        checks["database"] == "ok"
        and checks["hazard_tables"] == "ok"
    )

    return JSONResponse(
        {"status": "ready" if ok else "not_ready", **checks},
        status_code=200 if ok else 503
    )
