"""Image upload with validation. Files are stored under a random name; the uploaded name is metadata only."""
import hashlib
import os
import re
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..audit import audit
from ..config import settings
from ..database import get_db
from ..models import ImageAsset, User
from ..roles import COORDINATOR, FIELD_WORKER
from ..schemas import ImageOut
from ..security import current_user, require_roles
from .incidents import get_incident_or_404

router = APIRouter(tags=["images"], dependencies=[Depends(current_user)])

# (leading bytes, kind, content type). The kind comes from the file's own bytes, never from its name.
SIGNATURES = (
    (b"II*\x00", "tiff", "image/tiff"),
    (b"MM\x00*", "tiff", "image/tiff"),
    (b"II+\x00", "tiff", "image/tiff"),   # BigTIFF
    (b"MM\x00+", "tiff", "image/tiff"),
    (b"\x89PNG\r\n\x1a\n", "png", "image/png"),
    (b"\xff\xd8\xff", "jpeg", "image/jpeg"),
)
EXTENSION = {"tiff": ".tif", "png": ".png", "jpeg": ".jpg"}


def detect_kind(head: bytes):
    for magic, kind, content_type in SIGNATURES:
        if head.startswith(magic):
            return kind, content_type
    return None


def clean_filename(name: str | None) -> str:
    base = Path((name or "upload").replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ]", "_", base)[:255]
    return base or "upload"


@router.post("/incidents/{incident_id}/images", response_model=ImageOut, status_code=201)
def upload_image(
    incident_id: int,
    file: UploadFile = File(...),
    user: User = Depends(require_roles(COORDINATOR, FIELD_WORKER)),
    db: Session = Depends(get_db),
):
    incident = get_incident_or_404(db, incident_id)
    if incident.status == "closed":
        raise HTTPException(409, "Incident is closed")

    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    temp = upload_dir / f".incoming-{uuid4().hex}"
    final = None
    digest, size, head = hashlib.sha256(), 0, b""
    try:
        with open(temp, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                if not head:
                    head = chunk[:16]
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File larger than {settings.MAX_UPLOAD_MB} MB")
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, "Empty file")
        detected = detect_kind(head)
        if not detected:
            raise HTTPException(415, "Unsupported file type. Allowed: TIFF, PNG, JPEG")
        kind, content_type = detected
        sha = digest.hexdigest()
        if db.scalar(select(ImageAsset.id).where(ImageAsset.incident_id == incident.id, ImageAsset.sha256 == sha)):
            raise HTTPException(409, "This file was already uploaded to this incident")

        stored = f"{uuid4().hex}{EXTENSION[kind]}"
        final = upload_dir / stored
        os.replace(temp, final)
        asset = ImageAsset(
            incident_id=incident.id, uploaded_by=user.id, original_filename=clean_filename(file.filename),
            stored_name=stored, kind=kind, content_type=content_type, size_bytes=size, sha256=sha,
        )
        db.add(asset)
        db.flush()
        audit(db, user.id, "image_uploaded", f"id={asset.id} incident={incident.id} kind={kind} bytes={size}", commit=False)
        db.commit()
        return asset
    except BaseException:
        db.rollback()
        for leftover in (temp, final):
            if leftover is not None and leftover.exists():
                leftover.unlink()
        raise


@router.get("/incidents/{incident_id}/images", response_model=list[ImageOut])
def list_images(incident_id: int, limit: int = Query(default=100, ge=1, le=500), offset: int = Query(default=0, ge=0), db: Session = Depends(get_db)):
    get_incident_or_404(db, incident_id)
    q = select(ImageAsset).where(ImageAsset.incident_id == incident_id).order_by(ImageAsset.id).limit(limit).offset(offset)
    return db.scalars(q).all()


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, db: Session = Depends(get_db)):
    asset = db.get(ImageAsset, image_id)
    if not asset:
        raise HTTPException(404, "Image not found")
    return asset


@router.get("/images/{image_id}/file")
def download_image(image_id: int, db: Session = Depends(get_db)):
    asset = db.get(ImageAsset, image_id)
    if not asset:
        raise HTTPException(404, "Image not found")
    path = Path(settings.UPLOAD_DIR) / asset.stored_name
    if not path.is_file():
        raise HTTPException(404, "File is missing on the server")
    return FileResponse(
        path, media_type=asset.content_type, filename=f"image-{asset.id}{EXTENSION[asset.kind]}",
        content_disposition_type="attachment", headers={"X-Content-Type-Options": "nosniff"},
    )
