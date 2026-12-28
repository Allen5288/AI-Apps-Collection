import uuid
from pathlib import Path

from fastapi import UploadFile

UPLOAD_DIR = Path("./uploaded_docs").resolve()
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per PDF


def save_uploaded_files(files: list[UploadFile]) -> list[str]:
    """Save validated PDF uploads safely inside UPLOAD_DIR with size limits."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_paths = []

    for file in files:
        base = Path(file.filename or "").name
        if not base or not base.lower().endswith(".pdf"):
            raise ValueError("Only .pdf uploads are allowed")
        target = (UPLOAD_DIR / f"{uuid.uuid4().hex}-{base}").resolve()
        if UPLOAD_DIR not in target.parents:
            raise ValueError("Invalid upload filename")
        total = 0
        try:
            with open(target, "wb") as f:
                while chunk := file.file.read(64 * 1024):
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise ValueError("PDF exceeds 10 MB upload limit")
                    f.write(chunk)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        file_paths.append(str(target))

    return file_paths