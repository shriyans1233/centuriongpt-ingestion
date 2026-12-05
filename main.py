import hashlib
import hmac
import os
from io import BytesIO
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

app = FastAPI(title="CenturionGPT PDF Ingestion", version="1.0.0")

BUCKET = "cutm-learning-records"
TABLE = "cutm_academic_chunks"
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
CHUNK_SIZE = 4200
CHUNK_OVERLAP = 350
BATCH_SIZE = 100


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    storage_path: str = Field(min_length=1, max_length=700)
    campus: Optional[str] = None
    school: Optional[str] = None
    programme: Optional[str] = None
    branch: Optional[str] = None
    semester_scope: Optional[str] = None
    academic_year: Optional[str] = None
    version: Optional[str] = None


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise HTTPException(status_code=500, detail=f"Server configuration missing: {name}")
    return value


def validate_storage_path(path: str) -> str:
    path = path.strip()
    if not path or path.startswith("/") or "\\" in path:
        raise HTTPException(status_code=400, detail="Invalid storage_path.")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise HTTPException(status_code=400, detail="Invalid storage_path.")
    if not path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files can be ingested.")
    return path


def split_text(text: str):
    text = " ".join((text or "").split())
    if not text:
        return []
    if len(text) <= CHUNK_SIZE:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            # Prefer a word boundary without producing tiny chunks.
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def supabase_headers(key: str):
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "centuriongpt-ingestion"}


@app.post("/ingest")
async def ingest(request: IngestRequest, authorization: Optional[str] = Header(default=None)):
    expected = required_env("INGESTION_API_KEY")
    supplied = authorization or ""
    if not supplied.startswith("Bearer ") or not hmac.compare_digest(supplied[7:], expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")

    storage_path = validate_storage_path(request.storage_path)
    supabase_url = required_env("SUPABASE_URL").rstrip("/")
    service_key = required_env("SUPABASE_SERVICE_ROLE_KEY")

    encoded_path = quote(storage_path, safe="/")
    download_url = f"{supabase_url}/storage/v1/object/{BUCKET}/{encoded_path}"
    headers = supabase_headers(service_key)

    async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
        response = await client.get(download_url, headers=headers)
        if response.status_code == 404:
            raise HTTPException(status_code=404, detail="PDF not found in the configured Storage bucket.")
        if response.status_code >= 400:
            raise HTTPException(status_code=502, detail="Could not download PDF from Supabase Storage.")
        pdf_bytes = response.content

        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB limit.")
        if len(pdf_bytes) < 8 or not pdf_bytes.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="The stored file does not have a valid PDF header.")

        try:
            reader = PdfReader(BytesIO(pdf_bytes), strict=True)
            if reader.is_encrypted:
                raise HTTPException(status_code=400, detail="Encrypted PDFs are not supported.")
            page_count = len(reader.pages)
            if page_count == 0 or page_count > MAX_PAGES:
                raise HTTPException(status_code=400, detail=f"PDF must contain between 1 and {MAX_PAGES} pages.")
            extracted_pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                extracted_pages.append((page_number, page.extract_text() or ""))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF parsing failed: {type(exc).__name__}.") from exc

        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        document_id = hashlib.sha256(f"{storage_path}:{sha256}".encode("utf-8")).hexdigest()
        filename = PurePosixPath(storage_path).name

        rows = []
        for page_number, page_text in extracted_pages:
            for part_number, chunk in enumerate(split_text(page_text), start=1):
                row_id = hashlib.sha256(
                    f"{document_id}:{page_number}:{part_number}".encode("utf-8")
                ).hexdigest()
                rows.append({
                    "id": row_id,
                    "document_id": document_id,
                    "source_filename": filename,
                    "source_path": storage_path,
                    "sha256": sha256,
                    "campus": request.campus,
                    "school": request.school,
                    "programme": request.programme,
                    "branch": request.branch,
                    "semester_scope": request.semester_scope,
                    "academic_year": request.academic_year,
                    "version": request.version,
                    "page_start": page_number,
                    "page_end": page_number,
                    "part": part_number,
                    "content": chunk,
                })

        if not rows:
            raise HTTPException(
                status_code=422,
                detail="No selectable text was extracted. This may be a scanned PDF; OCR is not included."
            )

        table_url = f"{supabase_url}/rest/v1/{TABLE}"
        for offset in range(0, len(rows), BATCH_SIZE):
            batch = rows[offset:offset + BATCH_SIZE]
            upsert_headers = {
                **headers,
                "Prefer": "resolution=merge-duplicates,return=minimal",
            }
            result = await client.post(
                table_url,
                params={"on_conflict": "id"},
                headers=upsert_headers,
                json=batch,
            )
            if result.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Database import failed at chunk batch {offset // BATCH_SIZE + 1}: {result.text[:500]}"
                )

        # Remove older versions of this same Storage path only after the new version
        # has been fully inserted. Different paths retain separate source attribution.
        delete_headers = {**headers, "Prefer": "return=minimal"}
        delete_response = await client.delete(
            table_url,
            params={
                "source_path": f"eq.{storage_path}",
                "document_id": f"neq.{document_id}",
            },
            headers=delete_headers,
        )
        old_versions_removed = delete_response.status_code < 400

    return {
        "status": "completed",
        "source_path": storage_path,
        "source_filename": filename,
        "document_id": document_id,
        "sha256": sha256,
        "pages": page_count,
        "chunks_imported": len(rows),
        "old_versions_removed": old_versions_removed,
        "note": (
            "If old_versions_removed is false, the new version was imported but older rows "
            "may remain searchable. Check server logs and database before retrying."
        ),
    }
