"""Request and response shapes. Responses never include password hashes."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .roles import ALL_ROLES

Role = Literal["coordinator", "field_worker", "viewer", "auditor"]
Hazard = Literal["flood", "wildfire", "earthquake", "cyclone", "landslide", "tsunami", "drought"]
IncidentStatus = Literal["open", "monitoring", "closed"]

assert set(Role.__args__) == set(ALL_ROLES), "schemas.Role is out of sync with roles.ALL_ROLES"


def _password_ok(value: str) -> str:
    if len(value.encode("utf-8")) > 72:
        raise ValueError("password must be at most 72 bytes (bcrypt limit)")
    return value


def _both_or_neither(lat, lon):
    if (lat is None) != (lon is None):
        raise ValueError("latitude and longitude must be given together")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---- users ----
class UserOut(ORM):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: datetime


class MeOut(ORM):
    id: int
    username: str
    role: str


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    password: str = Field(min_length=10, max_length=72)
    role: Role

    _check = field_validator("password")(_password_ok)


class UserUpdate(BaseModel):
    role: Role | None = None
    is_active: bool | None = None

    @model_validator(mode="after")
    def _something_to_change(self):
        if self.role is None and self.is_active is None:
            raise ValueError("give role and/or is_active")
        return self


class PasswordSet(BaseModel):
    password: str = Field(min_length=10, max_length=72)

    _check = field_validator("password")(_password_ok)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=200)
    new_password: str = Field(min_length=10, max_length=72)

    _check = field_validator("new_password")(_password_ok)


# ---- recommendations and audit ----
class RecIn(BaseModel):
    hazard: str = Field(default="", max_length=30)
    district: str = Field(max_length=100)
    state: str = Field(max_length=100)
    risk_level: str = Field(max_length=20)
    action: str = Field(max_length=5000)
    incident_id: int | None = None


class DecisionIn(BaseModel):
    approve: bool
    reason: str | None = Field(default=None, max_length=1000)


class RecommendationOut(ORM):
    id: int
    hazard: str
    district: str
    state: str
    risk_level: str
    action: str
    status: str
    incident_id: int | None
    created_by: int
    decided_by: int | None
    decided_at: datetime | None
    decision_reason: str | None
    created_at: datetime


class AuditOut(ORM):
    id: int
    user_id: int | None
    event: str
    detail: str
    at: datetime


# ---- incidents, reports, images ----
class IncidentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    hazard: Hazard
    district: str | None = Field(default=None, max_length=100)
    state: str | None = Field(default=None, max_length=100)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def _coords(self):
        _both_or_neither(self.latitude, self.longitude)
        return self


class IncidentStatusUpdate(BaseModel):
    status: IncidentStatus


class IncidentOut(ORM):
    id: int
    title: str
    description: str
    hazard: str
    status: str
    district: str | None
    state: str | None
    latitude: float | None
    longitude: float | None
    created_by: int
    created_at: datetime
    closed_at: datetime | None


class ReportCreate(BaseModel):
    body: str = Field(min_length=1, max_length=5000)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def _coords(self):
        _both_or_neither(self.latitude, self.longitude)
        return self


class ReportOut(ORM):
    id: int
    incident_id: int
    author_id: int
    body: str
    latitude: float | None
    longitude: float | None
    created_at: datetime


class ImageOut(ORM):
    id: int
    incident_id: int
    uploaded_by: int
    original_filename: str
    kind: str
    content_type: str
    size_bytes: int
    sha256: str
    created_at: datetime


class AnalysisOut(ORM):
    id: int
    image_id: int
    created_by: int
    model_name: str
    model_sha256: str
    decision_threshold: float
    uncertain_margin: float
    result: dict
    created_at: datetime


# ---- accessibility ----
FacilityKind = Literal["hospital", "shelter", "fire_station", "police"]


class BlockedArea(BaseModel):
    """A closure reported by a person (for example a flooded stretch). The system never invents these."""
    lat: float = Field(ge=6, le=38)
    lon: float = Field(ge=67, le=98)
    radius_km: float = Field(gt=0, le=25)
    reason: str | None = Field(default=None, max_length=200)


class AccessibilityIn(BaseModel):
    lat: float = Field(ge=6, le=38)
    lon: float = Field(ge=67, le=98)
    kind: FacilityKind = "hospital"
    k: int = Field(default=3, ge=1, le=10)
    blocked: list[BlockedArea] = Field(default_factory=list, max_length=20)
    alternatives: int = Field(default=0, ge=0, le=2)


# ---- ML risk ----
class MlFloodIn(BaseModel):
    district: str = Field(min_length=1, max_length=100)
    state: str | None = Field(default=None, max_length=100)
    as_of: date | None = None

