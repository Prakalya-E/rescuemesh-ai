"""Risk assessment for a point location. Authenticated like the other routers."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models_live import RiskAssessment
from ..schemas import MlFloodIn
from ..security import current_user
from ..services import ml_risk, model_registry, risk_service
from ..services.geospatial_service import get_locator

router = APIRouter(prefix="/risk", tags=["risk"], dependencies=[Depends(current_user)])


class PredictIn(BaseModel):
    latitude: float = Field(ge=6.0, le=38.0, description="India region box")
    longitude: float = Field(ge=68.0, le=98.0, description="India region box")


@router.post("/predict")
def predict(body: PredictIn, db: Session = Depends(get_db)):
    """District hazard scores plus nearby live signals. Relative rankings, not warnings."""
    try:
        found = get_locator().locate(body.latitude, body.longitude)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    if found is None:
        raise HTTPException(404, "No Indian district boundary contains this point (offshore or outside India).")
    district, state = found
    return risk_service.assess(db, body.latitude, body.longitude, district, state)


@router.post("/ml/flood")
def ml_flood(body: MlFloodIn, db: Session = Depends(get_db)):
    """Flood risk for one district from the registered model, computed from weather data for the requested day.

    A relative ranking, not a probability or a warning. The result says which weather day it used and whether
    that is stale. Each result is saved to risk_assessments with the model version that produced it.
    """
    try:
        engine = ml_risk.get_flood_engine(model_registry.registered_versions(db, "flood"))
        result = engine.assess(body.district, body.state, body.as_of)
    except ml_risk.ModelNotRegistered as e:
        raise HTTPException(409, str(e))
    except ml_risk.MlRiskUnavailable as e:
        raise HTTPException(503, str(e))
    except ml_risk.UnknownDistrict as e:
        raise HTTPException(404, str(e))
    except ml_risk.AmbiguousDistrict as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))

    mv = model_registry.get_version(db, "flood", engine.version)
    inputs = {"weather_date": result["weather_date_used"], "as_of_requested": result["as_of_requested"],
              "features": result["features"], "rank": result["rank"], "of": result["of"], "stale": result["stale"]}
    recent = db.scalars(select(RiskAssessment).where(
        RiskAssessment.model_version_id == mv.id, RiskAssessment.hazard == "flood",
        RiskAssessment.district == result["district"], RiskAssessment.state == result["state"],
    ).order_by(RiskAssessment.id.desc()).limit(10)).all()
    same = next((a for a in recent if (a.inputs or {}).get("weather_date") == result["weather_date_used"]), None)
    if same is None:
        same = RiskAssessment(model_version_id=mv.id, hazard="flood", district=result["district"], state=result["state"],
                              latitude=result["latitude"], longitude=result["longitude"], risk_score=result["risk_score"],
                              risk_level=result["risk_level"], method="ml", inputs=inputs)
        db.add(same)
        db.commit()
    result["assessment_id"] = same.id
    return result

