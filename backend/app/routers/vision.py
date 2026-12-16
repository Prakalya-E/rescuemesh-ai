from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import vision_service
from ..audit import audit
from ..config import settings
from ..database import get_db
from ..models import ImageAnalysis, ImageAsset, User
from ..roles import COORDINATOR, FIELD_WORKER
from ..schemas import AnalysisOut
from ..security import current_user, require_roles

router = APIRouter(tags=["vision"], dependencies=[Depends(current_user)])


@router.post("/images/{image_id}/analyze", response_model=AnalysisOut, status_code=201)
def analyze_image(image_id: int, user: User = Depends(require_roles(COORDINATOR, FIELD_WORKER)), db: Session = Depends(get_db)):
    asset = db.get(ImageAsset, image_id)
    if not asset:
        raise HTTPException(404, "Image not found")
    if asset.kind != "tiff":
        raise HTTPException(415, "Only 2-band Sentinel-1 TIFF radar chips can be analysed")
    path = Path(settings.UPLOAD_DIR) / asset.stored_name
    if not path.is_file():
        raise HTTPException(404, "File is missing on the server")
    try:
        bundle = vision_service.load_model_bundle(settings.VISION_MODEL_PATH)
    except vision_service.VisionUnavailable as exc:
        raise HTTPException(503, str(exc))
    try:
        result = vision_service.analyze_stored_image(path, bundle, settings.VISION_UNCERTAIN_MARGIN)
    except ValueError as exc:
        raise HTTPException(422, str(exc))

    row = ImageAnalysis(
        image_id=asset.id, created_by=user.id, model_name=bundle["name"], model_sha256=bundle["sha256"],
        decision_threshold=bundle["threshold"], uncertain_margin=settings.VISION_UNCERTAIN_MARGIN, result=result,
    )
    db.add(row)
    db.flush()
    audit(db, user.id, "image_analyzed", f"id={row.id} image={asset.id} model={bundle['sha256'][:12]}", commit=False)
    db.commit()
    return row


@router.get("/images/{image_id}/analyses", response_model=list[AnalysisOut])
def list_analyses(image_id: int, limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)):
    if not db.get(ImageAsset, image_id):
        raise HTTPException(404, "Image not found")
    q = select(ImageAnalysis).where(ImageAnalysis.image_id == image_id).order_by(ImageAnalysis.id.desc()).limit(limit)
    return db.scalars(q).all()


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    row = db.get(ImageAnalysis, analysis_id)
    if not row:
        raise HTTPException(404, "Analysis not found")
    return row
