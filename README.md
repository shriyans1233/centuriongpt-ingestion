# CenturionGPT PDF Ingestion Service

A private server-side service that downloads a PDF from the Supabase Storage bucket
`cutm-learning-records`, validates and extracts it with `pypdf`, chunks the text, and
upserts it into the existing `public.cutm_academic_chunks` table.

## Files

- `main.py` — FastAPI application
- `requirements.txt` — pinned Python dependencies

## Railway setup

Set these variables in the Railway service's **Variables** tab:

- `SUPABASE_URL` — your Supabase project URL
- `SUPABASE_SERVICE_ROLE_KEY` — your Supabase service-role key
- `INGESTION_API_KEY` — a long random secret used to protect the `/ingest` endpoint

Keep all three values server-side. Never put the service-role key or ingestion key in
browser code or expose them to students.

Railway should detect Python and install `requirements.txt`. The start command is:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

## Endpoints

- `GET /health` — basic health check
- `POST /ingest` — administrator-triggered ingestion

Example request body:

```json
{
  "storage_path": "Classroom Learning SoM (2 Pages).pdf",
  "campus": "Not specified in source",
  "school": "School of Management",
  "programme": "BBA",
  "branch": null,
  "semester_scope": null,
  "academic_year": null,
  "version": null
}
```

Send the request with this header:

```text
Authorization: Bearer YOUR_INGESTION_API_KEY
```

The `storage_path` is relative to the fixed private bucket. Do not include a bucket name
or leading slash.

## Safety and behavior

- The service downloads the original PDF itself; it does not accept browser-supplied text.
- PDF parsing is performed server-side using `pypdf`.
- Maximum PDF size: 25 MB.
- Maximum page count: 500.
- Encrypted PDFs are rejected.
- Scanned/image-only PDFs with no extractable text are rejected; OCR is not included.
- Chunks are 4,200 characters with 350-character overlap, split within each page.
- The service uses deterministic IDs and upserts into the existing table.
- After all new chunks are imported, it attempts to remove older versions of the same
  Storage path. If cleanup fails, the response reports that older rows may remain.
- PDFs stored at different paths retain separate source attribution, even if their bytes
  are identical.
- This service does not create or alter database tables or RPC functions.

## Important

Do not call `/ingest` from browser JavaScript. The Websim backend must call it using
server-side environment variables after verifying the administrator's identity.
