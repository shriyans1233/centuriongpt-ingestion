import asyncio
import hashlib
import hmac
import os
from io import BytesIO
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

app = FastAPI(title="CenturionGPT API", version="2.0.0")

BUCKET = "cutm-learning-records"
TABLE = "cutm_academic_chunks"
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
CHUNK_SIZE = 4200
CHUNK_OVERLAP = 350
BATCH_SIZE = 100

ALLOWED_ORIGINS = [
    x.strip().rstrip("/")
    for x in os.getenv("CORS_ALLOWED_ORIGINS", "https://centuriongpt.on.websim.com").split(",")
    if x.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Supabase-Access-Token", "Authorization"],
)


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


class ApiError(Exception):
    def __init__(self, status, code, message, details="", hint=""):
        self.status, self.code, self.message = status, code, message
        self.details, self.hint = details, hint


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content={
        "error": exc.message, "code": exc.code, "status": exc.status,
        "details": exc.details, "hint": exc.hint,
    })



import logging
import traceback

logger = logging.getLogger("centuriongpt")

@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.error(
        "Unhandled error on %s %s: %s",
        request.method,
        request.url.path,
        type(exc).__name__,
    )
    logger.error(
        "Traceback:\n%s",
        "".join(traceback.format_tb(exc.__traceback__)),
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "The Learning Record service encountered an unexpected error.",
            "code": "LEARNING_RECORD_ERROR",
            "status": 500,
            "details": "",
            "hint": "",
        },
    )



def required_env(name):
    value = os.getenv(name)
    if not value:
        raise ApiError(500, "SERVER_CONFIGURATION_MISSING", f"Server configuration missing: {name}")
    return value


def supabase_headers(key):
    return {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def fail(status, code, message, details=""):
    raise ApiError(status, code, message, details)


async def verified_identity(token):
    if not token:
        fail(401, "AUTH_TOKEN_MISSING", "Authentication token is required.",
             {"expectedHeader": "X-Supabase-Access-Token"})
    session_url = os.getenv(
        "WEB_SIM_SESSION_URL", "https://centuriongpt.on.websim.com/api/auth/session"
    ).strip()
    if not session_url:
        fail(503, "AUTH_CONFIG_MISSING", "Authentication verification is not configured.")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(session_url, headers={"X-Supabase-Access-Token": token})
    except httpx.HTTPError:
        fail(502, "AUTH_VERIFICATION_UNAVAILABLE", "Could not verify the university session.")
    try:
        data = response.json()
    except ValueError:
        data = {}
    if response.status_code != 200:
        code = data.get("code") if isinstance(data, dict) else None
        message = data.get("error") if isinstance(data, dict) else None
        details = data.get("details", "") if isinstance(data, dict) else ""
        status = response.status_code
        if status in (401, 403, 503):
            fail(status, code or ("AUTH_CONFIG_MISSING" if status == 503 else "SUPABASE_SESSION_REJECTED"),
                 message or "The university session was rejected.", details)
        fail(502, "AUTH_VERIFICATION_FAILED", "Could not verify the university session.")
    if not isinstance(data, dict) or not data.get("id") or data.get("role") not in ("student", "faculty", "admin"):
        fail(502, "AUTH_SESSION_INVALID", "The university session response was invalid.")
    return data


async def require_role(token, allowed):
    identity = await verified_identity(token)
    if identity["role"] not in allowed:
        if allowed == ("admin",):
            fail(403, "ADMIN_REQUIRED", "Administrator access is required to ingest PDFs.")
        fail(403, "STUDENT_REQUIRED", "This tool is for student accounts.")
    return identity


async def verified_ai_authorization(token):
    """Ask Websim to validate the user's session and authoritative D1 role."""
    if not token:
        fail(401, "AUTH_TOKEN_MISSING", "Authentication token is required.",
             {"expectedHeader": "X-Supabase-Access-Token"})

    authorization_url = os.getenv(
        "WEB_SIM_AI_AUTHORIZATION_URL",
        "https://centuriongpt.on.websim.com/api/internal/ai/authorization",
    ).strip()
    if not authorization_url:
        fail(503, "AUTH_CONFIG_MISSING", "AI authorization is not configured.")

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                authorization_url,
                headers={"X-Supabase-Access-Token": token},
            )
    except httpx.HTTPError:
        fail(502, "AUTH_VERIFICATION_UNAVAILABLE",
             "Could not verify the university session.")

    try:
        data = response.json()
    except ValueError:
        data = {}

    if response.status_code != 200:
        code = data.get("code") if isinstance(data, dict) else None
        message = data.get("error") if isinstance(data, dict) else None
        status = response.status_code
        if status in (401, 403, 503):
            fail(status, code or "AI_AUTHORIZATION_REJECTED",
                 message or "The university session was rejected.")
        fail(502, "AI_AUTHORIZATION_FAILED",
             "Could not verify the university session.")

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("user_id"), str)
        or not data.get("user_id")
        or data.get("role") not in ("student", "faculty", "admin")
        or not isinstance(data.get("authorized"), bool)
    ):
        fail(502, "AI_AUTHORIZATION_INVALID",
             "The university authorization response was invalid.")

    if not data["authorized"] or data["role"] not in ("student", "admin"):
        fail(403, "AI_ROLE_NOT_ALLOWED",
             "This account is not authorized to use AI chat.")

    return data


def split_text(text):
    text = " ".join((text or "").split())
    if not text:
        return []
    if len(text) <= CHUNK_SIZE:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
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


def valid_pdf_path(path, max_length=500):
    if (not path or len(path) > max_length or path.startswith("/") or "\\" in path
            or any(p in ("", ".", "..") for p in path.split("/"))
            or not path.lower().endswith(".pdf")):
        return False
    return True


async def ingest_pdf(req):
    path = req.storage_path.strip()
    if not valid_pdf_path(path, 700):
        fail(400, "PDF_PATH_INVALID", "Choose a valid PDF path.")
    base = required_env("SUPABASE_URL").rstrip("/")
    key = required_env("SUPABASE_SERVICE_ROLE_KEY")
    url = f"{base}/storage/v1/object/{BUCKET}/{quote(path, safe='/')}"
    headers = supabase_headers(key)

    async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
        response = await client.get(url, headers=headers)
        if response.status_code == 404:
            fail(404, "PDF_NOT_FOUND", "PDF not found in the configured Storage bucket.")
        if response.status_code >= 400:
            fail(502, "PDF_DOWNLOAD_FAILED", "Could not download PDF from Supabase Storage.")
        raw = response.content
        if len(raw) > MAX_PDF_BYTES:
            fail(413, "PDF_TOO_LARGE", "PDF exceeds the 25 MB limit.")
        if len(raw) < 8 or not raw.startswith(b"%PDF-"):
            fail(400, "PDF_INVALID", "The stored file does not have a valid PDF header.")
        try:
            reader = PdfReader(BytesIO(raw), strict=True)
            if reader.is_encrypted:
                fail(400, "PDF_ENCRYPTED", "Encrypted PDFs are not supported.")
            page_count = len(reader.pages)
            if page_count == 0 or page_count > MAX_PAGES:
                fail(400, "PDF_PAGE_LIMIT", f"PDF must contain between 1 and {MAX_PAGES} pages.")
            pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
        except ApiError:
            raise
        except Exception as exc:
            fail(400, "PDF_PARSE_FAILED", f"PDF parsing failed: {type(exc).__name__}.")

        sha = hashlib.sha256(raw).hexdigest()
        doc_id = hashlib.sha256(f"{path}:{sha}".encode()).hexdigest()
        filename = PurePosixPath(path).name
        rows = []
        for page_no, page_text in pages:
            for part_no, chunk in enumerate(split_text(page_text), 1):
                row_id = hashlib.sha256(f"{doc_id}:{page_no}:{part_no}".encode()).hexdigest()
                rows.append({
                    "id": row_id, "document_id": doc_id, "source_filename": filename,
                    "source_path": path, "sha256": sha, "campus": req.campus,
                    "school": req.school, "programme": req.programme, "branch": req.branch,
                    "semester_scope": req.semester_scope, "academic_year": req.academic_year,
                    "version": req.version, "page_start": page_no, "page_end": page_no,
                    "part": part_no, "content": chunk,
                })
        if not rows:
            fail(422, "PDF_NO_SELECTABLE_TEXT",
                 "No selectable text was extracted. This may be a scanned PDF; OCR is not included.")
        table = f"{base}/rest/v1/{TABLE}"
        for offset in range(0, len(rows), BATCH_SIZE):
            result = await client.post(
                table, params={"on_conflict": "id"},
                headers={**headers, "Prefer": "resolution=merge-duplicates,return=minimal"},
                json=rows[offset:offset + BATCH_SIZE],
            )
            if result.status_code >= 400:
                fail(502, "DATABASE_IMPORT_FAILED",
                     f"Database import failed at chunk batch {offset // BATCH_SIZE + 1}: {result.text[:500]}")
        deleted = await client.delete(
            table,
            params={"source_path": f"eq.{path}", "document_id": f"neq.{doc_id}"},
            headers={**headers, "Prefer": "return=minimal"},
        )
        old_removed = deleted.status_code < 400
    return {
        "status": "completed", "source_path": path, "source_filename": filename,
        "document_id": doc_id, "sha256": sha, "pages": page_count,
        "chunks_imported": len(rows), "old_versions_removed": old_removed,
        "note": "If old_versions_removed is false, older rows may remain searchable.",
    }


@app.get("/api/admin/users")
async def admin_list_users(
    q: str = "",
    x_supabase_access_token: Optional[str] = Header(default=None),
):
    """Search registered Supabase Auth users; role assignments remain in Websim."""
    await require_role(x_supabase_access_token, ("admin",))

    base = required_env("SUPABASE_URL").rstrip("/")
    key = required_env("SUPABASE_SERVICE_ROLE_KEY")
    params = {"page": 1, "per_page": 1000}

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{base}/auth/v1/admin/users",
            params=params,
            headers=supabase_headers(key),
        )

    if response.status_code >= 400:
        fail(502, "ADMIN_USER_LOOKUP_FAILED",
             "Could not search registered accounts in Supabase Auth.",
             {"upstreamStatus": response.status_code})

    try:
        payload = response.json()
    except ValueError:
        fail(502, "ADMIN_USER_LOOKUP_INVALID", "Supabase returned an invalid user list.")

    users = payload.get("users", []) if isinstance(payload, dict) else []
    if not isinstance(users, list):
        users = []

    term = q.strip().casefold()[:254]
    results = []
    for user in users:
        if not isinstance(user, dict):
            continue
        email = user.get("email") or ""
        if term and term not in email.casefold():
            continue
        results.append({
            "id": user.get("id"),
            "email": email,
            "created_at": user.get("created_at"),
        })

    return {"users": results, "count": len(results)}



class GeminiChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Optional[str] = Field(default="gemini-2.5-flash", min_length=1, max_length=100)
    input: object
    system_instruction: Optional[object] = None
    store: Optional[bool] = False


def gemini_contents(value):
    if isinstance(value, str):
        if not value.strip():
            fail(400, "AI_INPUT_REQUIRED", "Chat input cannot be empty.")
        return [{"role": "user", "parts": [{"text": value}]}]
    if isinstance(value, list):
        # Accept the typed text/image blocks sent by the CenturionGPT Websim Worker.
        if value and all(
            isinstance(item, dict) and item.get("type") in ("text", "image")
            for item in value
        ):
            parts = []
            for item in value:
                if item["type"] == "text":
                    text_value = item.get("text")
                    if isinstance(text_value, str) and text_value.strip():
                        parts.append({"text": text_value})
                else:
                    mime_type = item.get("mime_type")
                    image_data = item.get("data")
                    if (
                        mime_type not in ("image/jpeg", "image/png", "image/webp")
                        or not isinstance(image_data, str)
                        or not image_data.strip()
                    ):
                        fail(400, "AI_INPUT_INVALID", "Chat image input is invalid.")
                    parts.append({
                        "inlineData": {"mimeType": mime_type, "data": image_data}
                    })
            if parts:
                return [{"role": "user", "parts": parts}]
        contents = []
        for item in value:
            if not isinstance(item, dict):
                continue
            # Accept Gemini content objects directly.
            if isinstance(item.get("parts"), list):
                contents.append(item)
                continue
            # Also accept role/content message objects from chat clients.
            text_value = item.get("content")
            if isinstance(text_value, str) and text_value.strip():
                role = "model" if item.get("role") in ("assistant", "model") else "user"
                contents.append({"role": role, "parts": [{"text": text_value}]})
        if contents:
            return contents
    fail(400, "AI_INPUT_INVALID", "Chat input must be text or a non-empty message list.")


@app.post("/api/ai/chat")
async def ai_chat(
    req: GeminiChatRequest,
    x_supabase_access_token: Optional[str] = Header(default=None),
):
    # Websim verifies the session and authoritative D1 role for every AI request.
    await verified_ai_authorization(x_supabase_access_token)

    api_key = required_env("GEMINI_API_KEY")
    model = (req.model or "gemini-2.5-flash").strip()
    if not model.startswith("models/"):
        model = f"models/{model}"
    contents = gemini_contents(req.input)
    payload = {"contents": contents}

    if req.system_instruction is not None:
        instruction = req.system_instruction
        if isinstance(instruction, str):
            instruction = {"parts": [{"text": instruction}]}
        if not isinstance(instruction, dict):
            fail(400, "AI_SYSTEM_INSTRUCTION_INVALID", "System instruction must be text or a Gemini instruction object.")
        payload["systemInstruction"] = instruction

    url = f"https://generativelanguage.googleapis.com/v1beta/{model}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = None
            for attempt in range(2):
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                )
                # Retry only transient provider/server failures; never retry client errors.
                if response.status_code not in (502, 503, 504) or attempt == 1:
                    break
                logger.warning(
                    "Gemini returned transient HTTP %s; retrying once (attempt %s/2)",
                    response.status_code,
                    attempt + 1,
                )
                await asyncio.sleep(1)
    except httpx.HTTPError as exc:
        logger.warning("Gemini request transport failure: %s", type(exc).__name__)
        fail(502, "GEMINI_UNAVAILABLE", "Gemini could not be reached. Please try again.")

    if response.status_code >= 400:
        # Gemini's structured error message describes the rejected field/parameter.
        # Do not log or return the request payload, API key, or raw provider body.
        try:
            provider_error = response.json()
            provider_message = provider_error.get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            provider_message = ""
        if not isinstance(provider_message, str):
            provider_message = ""
        provider_message = " ".join(provider_message.split())[:500]
        logger.error(
            "Gemini request failed with HTTP %s: %s",
            response.status_code,
            provider_message or "No provider message",
        )
        fail(502, "GEMINI_REQUEST_FAILED", "Gemini could not complete the request.",
             {"upstreamStatus": response.status_code, "upstreamMessage": provider_message})

    try:
        data = response.json()
        parts = data["candidates"][0]["content"]["parts"]
        reply = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
    except (ValueError, KeyError, IndexError, TypeError):
        fail(502, "GEMINI_RESPONSE_INVALID", "Gemini returned an invalid response.")

    if not reply.strip():
        fail(502, "GEMINI_EMPTY_RESPONSE", "Gemini returned an empty response.")
    return {"reply": reply}

@app.get("/health")
async def health():
    return {"status": "ok", "service": "centuriongpt-ingestion"}


# Retained for the original server-to-server ingestion integration.
@app.post("/ingest")
async def internal_ingest(req: IngestRequest, authorization: Optional[str] = Header(default=None)):
    expected = required_env("INGESTION_API_KEY")
    supplied = authorization or ""
    if not supplied.startswith("Bearer ") or not hmac.compare_digest(supplied[7:], expected):
        fail(401, "UNAUTHORIZED", "Unauthorized.")
    return await ingest_pdf(req)



@app.get("/api/learning-record/templates")
async def templates(x_supabase_access_token: Optional[str] = Header(default=None)):
    await require_role(x_supabase_access_token, ("student", "admin"))

    base = required_env("SUPABASE_URL").rstrip("/")
    key = required_env("SUPABASE_SERVICE_ROLE_KEY")

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{base}/storage/v1/object/list/{BUCKET}",
            headers=supabase_headers(key),
            json={
                "prefix": "",
                "limit": 100,
                "sortBy": {"column": "name", "order": "asc"},
            },
        )

    if response.status_code >= 400:
        fail(
            502,
            "TEMPLATE_BUCKET_UNAVAILABLE",
            "Could not load official templates from the cutm-learning-records bucket.",
            {"upstreamStatus": response.status_code},
        )

    try:
        objects = response.json()
        print("TEMPLATE DEBUG type:", type(objects).__name__)

        if isinstance(objects, list):
            print(
                "TEMPLATE DEBUG names:",
                [
                    obj.get("name")
                    for obj in objects
                    if isinstance(obj, dict)
                ],
            )
        else:
            print("TEMPLATE DEBUG response:", str(objects)[:1000])

    except ValueError:
        print("TEMPLATE DEBUG non-JSON:", response.text[:500])
        objects = []

    result = []

    if isinstance(objects, list):
        for obj in objects:
            if isinstance(obj, dict) and str(obj.get("name", "")).lower().endswith(".pdf"):
                name = obj["name"]
                result.append({
                    "name": name,
                    "path": name,
                    "metadata": obj.get("metadata") or {},
                })

    return {"templates": result}



@app.post("/api/learning-record/template-url")
async def template_url(request: Request, x_supabase_access_token: Optional[str] = Header(default=None)):
    await require_role(x_supabase_access_token, ("student", "admin"))
    try:
        body = await request.json()
    except Exception:
        fail(400, "BODY_INVALID", "Invalid template request.")
    path = body.get("path") if isinstance(body, dict) else None
    if not isinstance(path, str) or not valid_pdf_path(path.strip()):
        fail(400, "TEMPLATE_PATH_INVALID", "Choose a valid template.")
    path = path.strip()
    base, key = required_env("SUPABASE_URL").rstrip("/"), required_env("SUPABASE_SERVICE_ROLE_KEY")
    encoded = "/".join(quote(part, safe="") for part in path.split("/"))
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{base}/storage/v1/object/sign/{BUCKET}/{encoded}",
            headers=supabase_headers(key), json={"expiresIn": 900},
        )
    if response.status_code >= 400:
        fail(502, "TEMPLATE_SIGN_FAILED", "The official template could not be opened.")
    data = response.json()
    signed = data.get("signedURL") if isinstance(data, dict) else None
    if not isinstance(signed, str) or not signed:
        fail(502, "TEMPLATE_SIGN_FAILED", "The official template could not be opened.")
    if not signed.startswith("http"):
        signed = f"{base}/storage/v1{signed if signed.startswith('/') else '/' + signed}"
    return {"url": signed}


@app.post("/api/learning-record/retrieve")
async def retrieve(request: Request, x_supabase_access_token: Optional[str] = Header(default=None)):
    await require_role(x_supabase_access_token, ("student",))
    try:
        body = await request.json()
    except Exception:
        fail(400, "BODY_INVALID", "Invalid retrieval request.")
    if not isinstance(body, dict):
        fail(400, "BODY_INVALID", "Invalid retrieval request.")
    keys = ("school", "branch", "programme", "semester", "record_type", "query")
    query_text = " ".join(str(body[k]) for k in keys if body.get(k))[:1000]
    if len(query_text) < 3:
        fail(400, "CONTEXT_REQUIRED", "Choose a school, programme, semester and record type first.")
    base, key = required_env("SUPABASE_URL").rstrip("/"), required_env("SUPABASE_SERVICE_ROLE_KEY")
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            f"{base}/rest/v1/rpc/search_cutm_academic_chunks",
            headers=supabase_headers(key),
            json={"query_text": query_text, "result_limit": 8},
        )
    if response.status_code >= 400:
        fail(502, "ACADEMIC_RETRIEVAL_FAILED",
             "Academic document retrieval is unavailable. Check the existing search_cutm_academic_chunks RPC and chunk import.")
    try:
        rows = response.json()
    except ValueError:
        rows = []
    sources = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            start, end = row.get("page_start"), row.get("page_end")
            pages = str(start) if start == end else f"{start}-{end}"
            sources.append({
                "filename": row.get("source_filename"), "path": row.get("source_path"),
                "pages": pages, "school": row.get("school"), "programme": row.get("programme"),
                "branch": row.get("branch"), "semester": row.get("semester_scope"),
                "content": row.get("content"),
            })
    return {"sources": sources}


@app.post("/api/learning-record/ingest")
async def learning_record_ingest(request: Request, x_supabase_access_token: Optional[str] = Header(default=None)):
    await require_role(x_supabase_access_token, ("admin",))
    try:
        body = await request.json()
    except Exception:
        fail(400, "BODY_INVALID", "Invalid ingestion request.")
    if not isinstance(body, dict):
        fail(400, "BODY_INVALID", "Invalid ingestion request.")
    if set(body) - {"path", "metadata"}:
        fail(400, "PDF_TEXT_NOT_ACCEPTED",
             "Send the Storage path and academic metadata only. Railway downloads and parses the original PDF.")
    path = body.get("path")
    if not isinstance(path, str) or not valid_pdf_path(path.strip()):
        fail(400, "PDF_PATH_INVALID", "Choose a valid PDF path.")
    path = path.strip()
    metadata = body.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    def clean(value, limit, default="Not specified"):
        if value is None:
            return default
        value = str(value).strip()[:limit]
        return value if value else default

    campus = clean(metadata.get("campus"), 120, "")
    school = clean(metadata.get("school"), 160, "")
    programme = clean(metadata.get("programme"), 160, "")
    if not campus or not school or not programme:
        fail(400, "PDF_METADATA_REQUIRED", "Campus, school and programme are required.")
    req = IngestRequest(
        storage_path=path, campus=campus, school=school, programme=programme,
        branch=clean(metadata.get("branch"), 160),
        semester_scope=clean(metadata.get("semester_scope"), 80),
        academic_year=clean(metadata.get("academic_year"), 80),
        version=clean(metadata.get("version"), 120),
    )
    result = await ingest_pdf(req)
    return {
        "ok": True, "sourcePath": path, "upstreamStatus": 200,
        "message": f"Ingestion completed: {result['chunks_imported']} chunks imported from {result['pages']} pages.",
    }
