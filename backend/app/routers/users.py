from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..audit import audit
from ..database import get_db
from ..models import User
from ..roles import AUDITOR, COORDINATOR
from ..schemas import PasswordSet, UserCreate, UserOut, UserUpdate
from ..security import pwd, require_roles

router = APIRouter(prefix="/users", tags=["users"])


@router.post("", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, actor: User = Depends(require_roles(COORDINATOR)), db: Session = Depends(get_db)):
    if db.scalar(select(User.id).where(User.username == body.username)):
        raise HTTPException(409, "Username already exists")
    user = User(username=body.username, password_hash=pwd.hash(body.password), role=body.role)
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Username already exists")
    audit(db, actor.id, "user_created", f"id={user.id} role={user.role}", commit=False)
    db.commit()
    return user


@router.get("", response_model=list[UserOut])
def list_users(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _: User = Depends(require_roles(COORDINATOR, AUDITOR)),
    db: Session = Depends(get_db),
):
    return db.scalars(select(User).order_by(User.id).limit(limit).offset(offset)).all()


@router.patch("/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdate, actor: User = Depends(require_roles(COORDINATOR)), db: Session = Depends(get_db)):
    target = db.get(User, user_id, with_for_update=True)
    if not target:
        raise HTTPException(404, "User not found")
    if target.id == actor.id:
        raise HTTPException(403, "You cannot change your own role or status")
    changes = []
    if body.role is not None and body.role != target.role:
        changes.append(f"role {target.role}->{body.role}")
        target.role = body.role
    if body.is_active is not None and body.is_active != target.is_active:
        changes.append(f"is_active {target.is_active}->{body.is_active}")
        target.is_active = body.is_active
    if changes:
        audit(db, actor.id, "user_updated", f"id={target.id} " + "; ".join(changes), commit=False)
        db.commit()
    return target


@router.post("/{user_id}/password", status_code=204)
def reset_password(user_id: int, body: PasswordSet, actor: User = Depends(require_roles(COORDINATOR)), db: Session = Depends(get_db)):
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404, "User not found")
    if target.id == actor.id:
        raise HTTPException(403, "Use /auth/change-password for your own password")
    target.password_hash = pwd.hash(body.password)
    audit(db, actor.id, "user_password_reset", f"id={target.id}", commit=False)
    db.commit()
