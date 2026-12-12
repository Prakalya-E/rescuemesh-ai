"""Phase 2 hardening: self-approval, login throttling, audit content, disabled users, atomic decisions."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.config import settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import AuditLog, Recommendation, User
from backend.app.roles import ALL_ROLES, AUDITOR, COORDINATOR, FIELD_WORKER
from backend.app.security import pwd

PASSWORD = "Test-pass-123"
PASSWORD_HASH = pwd.hash(PASSWORD)
REC = {"hazard": "flood", "district": "Cachar", "state": "Assam", "risk_level": "severe", "action": "Open relief camps"}


@pytest.fixture()
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as db:
        for name, role in [("coord_a", COORDINATOR), ("coord_b", COORDINATOR), ("audit", AUDITOR), ("field", FIELD_WORKER)]:
            db.add(User(username=name, password_hash=PASSWORD_HASH, role=role))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    yield TestClient(app), Session
    app.dependency_overrides.clear()


def login(client, username, password=PASSWORD):
    return client.post("/auth/login", data={"username": username, "password": password})


def headers(client, username):
    r = login(client, username)
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def make_rec(client, username="coord_a"):
    r = client.post("/recommendations", headers=headers(client, username), json=REC)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_creator_cannot_decide_their_own_recommendation(env):
    client, Session = env
    rid = make_rec(client)
    r = client.post(f"/recommendations/{rid}/decision", headers=headers(client, "coord_a"), json={"approve": True})
    assert r.status_code == 403
    with Session() as db:
        assert db.get(Recommendation, rid).status == "pending"
        assert "recommendation_self_decision_blocked" in [e.event for e in db.scalars(select(AuditLog))]


def test_self_approval_can_be_enabled_explicitly(env, monkeypatch):
    client, _ = env
    monkeypatch.setattr(settings, "ALLOW_SELF_APPROVAL", True)
    rid = make_rec(client)
    assert client.post(f"/recommendations/{rid}/decision", headers=headers(client, "coord_a"), json={"approve": True}).status_code == 200


def test_another_coordinator_decision_records_who_when_and_why(env):
    client, Session = env
    rid = make_rec(client)
    r = client.post(f"/recommendations/{rid}/decision", headers=headers(client, "coord_b"),
                    json={"approve": False, "reason": "Road access unconfirmed"})
    assert r.status_code == 200
    with Session() as db:
        rec = db.get(Recommendation, rid)
        coord_b = db.scalar(select(User).where(User.username == "coord_b"))
        assert rec.status == "rejected" and rec.decided_by == coord_b.id
        assert rec.decided_at is not None and rec.decision_reason == "Road access unconfirmed"


def test_decision_reason_length_is_limited(env):
    client, _ = env
    rid = make_rec(client)
    r = client.post(f"/recommendations/{rid}/decision", headers=headers(client, "coord_b"),
                    json={"approve": True, "reason": "x" * 1001})
    assert r.status_code == 422


def test_failed_login_audit_never_stores_what_was_typed(env):
    client, Session = env
    typed = "my-secret-Password-typed-in-username-box"
    assert login(client, typed, "x").status_code == 401
    with Session() as db:
        details = [e.detail for e in db.scalars(select(AuditLog).where(AuditLog.event == "login_failed"))]
    assert details and all(typed not in d and "user_tag=" in d for d in details)


def test_repeated_failures_lock_the_account_even_for_the_right_password(env, monkeypatch):
    client, Session = env
    monkeypatch.setattr(settings, "LOGIN_MAX_FAILURES", 3)
    for _ in range(3):
        assert login(client, "coord_a", "wrong").status_code == 401
    blocked = login(client, "coord_a", PASSWORD)
    assert blocked.status_code == 429 and "Retry-After" in blocked.headers
    assert login(client, "coord_b").status_code == 200          # other accounts are unaffected
    with Session() as db:
        assert "login_blocked" in [e.event for e in db.scalars(select(AuditLog))]


def test_failures_outside_the_window_do_not_count(env, monkeypatch):
    client, _ = env
    monkeypatch.setattr(settings, "LOGIN_MAX_FAILURES", 2)
    monkeypatch.setattr(settings, "LOGIN_WINDOW_MINUTES", 0)    # window of zero: nothing is "recent"
    for _ in range(4):
        assert login(client, "coord_a", "wrong").status_code == 401
    assert login(client, "coord_a").status_code == 200


def test_unknown_user_gets_the_same_answer_as_a_wrong_password(env):
    client, _ = env
    a = login(client, "nobody", "whatever")
    b = login(client, "coord_a", "whatever")
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_disabled_user_cannot_log_in_and_existing_tokens_stop_working(env):
    client, Session = env
    h = headers(client, "field")
    assert client.get("/me", headers=h).status_code == 200
    with Session() as db:
        db.scalar(select(User).where(User.username == "field")).is_active = False
        db.commit()
    assert client.get("/me", headers=h).status_code == 401
    assert login(client, "field").status_code == 401


def test_new_users_are_active_by_default(env):
    _, Session = env
    with Session() as db:
        user = db.scalar(select(User).where(User.username == "audit"))
        assert user.is_active is True and user.created_at is not None


def test_database_rejects_an_unknown_role(env):
    _, Session = env
    with Session() as db:
        db.add(User(username="boss", password_hash="x", role="admin"))
        with pytest.raises(IntegrityError):
            db.commit()


def test_database_rejects_inconsistent_decisions(env):
    _, Session = env
    with Session() as db:
        uid = db.scalar(select(User.id))
        db.add(Recommendation(district="d", state="s", risk_level="high", action="a", status="approved", created_by=uid))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        db.add(Recommendation(district="d", state="s", risk_level="high", action="a", status="maybe", created_by=uid))
        with pytest.raises(IntegrityError):
            db.commit()


def test_all_roles_are_accepted_by_the_database(env):
    _, Session = env
    with Session() as db:
        for i, role in enumerate(ALL_ROLES):
            db.add(User(username=f"r{i}", password_hash="x", role=role))
        db.commit()


def test_hazard_limit_is_capped(env):
    client, _ = env
    h = headers(client, "field")
    assert client.get("/hazards/flood?limit=0", headers=h).status_code == 422
    assert client.get("/hazards/flood?limit=100000", headers=h).status_code == 422


def test_cors_allows_only_what_the_frontend_needs(env):
    client, _ = env
    r = client.options("/me", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "DELETE"})
    assert r.status_code == 400                                  # DELETE is not an allowed method
    ok = client.options("/me", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET",
                                        "Access-Control-Request-Headers": "authorization"})
    assert ok.status_code == 200
