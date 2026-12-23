"""GroundedRAG API: multi-tenant document question answering with citations, streaming and cost logging."""
from __future__ import annotations

import hmac
import io
import json
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from . import db
from .chunking import chunk_text
from .config import get_settings
from .prompts import ANSWER_SYSTEM, answer_prompt
from .providers import Usage, cost_usd, make_chat, make_embedder
from .retrieval import retrieve

settings = get_settings()
embedder = make_embedder(settings)
chat = make_chat(settings)
pool: ConnectionPool | None = None


def _configure(conn) -> None:
    conn.autocommit = True
    conn.row_factory = dict_row
    register_vector(conn)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global pool
    with db.connect(settings.database_url) as c:  # creates the extension before vector types are registered
        db.init_schema(c, settings.embed_dim)
    pool = ConnectionPool(settings.database_url, min_size=1, max_size=10, configure=_configure, open=True)
    yield
    pool.close()


app = FastAPI(title="GroundedRAG", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","), allow_methods=["*"], allow_headers=["*"])


def get_conn():
    with pool.connection() as conn:
        yield conn


def get_tenant(x_api_key: str = Header(...)) -> dict:
    with pool.connection() as conn:                   # released before the stream starts
        tenant = db.tenant_for_key(conn, x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return {"id": str(tenant["id"]), "name": tenant["name"]}


# ------------------------------------------------------------------ models
class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    return {"status": "ok", "chat_model": chat.model, "embed_model": embedder.model}


@app.post("/admin/tenants", status_code=201)
def create_tenant(body: TenantIn, x_admin_token: str = Header(...), conn=Depends(get_conn)):
    if not hmac.compare_digest(x_admin_token.encode(), settings.admin_token.encode()):  # constant-time compare
        raise HTTPException(status_code=403, detail="Forbidden")
    tid, key = db.create_tenant(conn, body.name)
    return {"tenant_id": tid, "api_key": key, "note": "Store the key now; it is not shown again."}


def _ingest(conn, tenant_id: str, title: str, text: str) -> dict:
    chunks = chunk_text(text, settings.chunk_words, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=422, detail="Document has no text")
    vectors = []
    for i in range(0, len(chunks), 64):  # batch embedding calls
        vectors += embedder.embed([c.content for c in chunks[i : i + 64]])
    doc_id = db.add_document(conn, tenant_id, title, chunks, vectors)
    return {"document_id": doc_id, "chunks": len(chunks)}


@app.post("/documents", status_code=201)
def add_document(body: DocumentIn, tenant=Depends(get_tenant), conn=Depends(get_conn)):
    return _ingest(conn, tenant["id"], body.title, body.text)


@app.post("/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...), title: str | None = Form(None), tenant=Depends(get_tenant), conn=Depends(get_conn)):
    raw = await file.read()
    if file.filename and file.filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
    else:
        text = raw.decode("utf-8", errors="replace")
    return _ingest(conn, tenant["id"], title or file.filename or "Untitled", text)


@app.get("/documents")
def documents(tenant=Depends(get_tenant), conn=Depends(get_conn)):
    return db.list_documents(conn, tenant["id"])


@app.delete("/documents/{doc_id}", status_code=204)
def remove_document(doc_id: str, tenant=Depends(get_tenant), conn=Depends(get_conn)):
    if not db.delete_document(conn, tenant["id"], doc_id):
        raise HTTPException(status_code=404, detail="Not found")


@app.get("/usage")
def usage(tenant=Depends(get_tenant), conn=Depends(get_conn)):
    return db.usage_summary(conn, tenant["id"])


def answer_events(tenant_id: str, question: str, top_k: int | None) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) pairs: one 'sources', many 'token', one 'done'. Holds no connection while generating."""
    t0 = time.perf_counter()
    usage = Usage()
    qvec = embedder.embed([question])[0]              # network call: no connection held
    with pool.connection() as conn:                   # borrow, read, give back
        hits = retrieve(conn, tenant_id, question, qvec, top_k or settings.top_k)
        log_id = db.start_query(conn, tenant_id, question, [h.id for h in hits], chat.model)
    yield "sources", {"sources": [
        {"n": i, "chunk_id": h.id, "document_id": h.document_id, "title": h.title, "heading": h.heading,
         "snippet": h.content[:300], "score": h.score}
        for i, h in enumerate(hits, start=1)
    ]}
    parts: list[str] = []
    if hits:
        for tok in chat.stream(ANSWER_SYSTEM, answer_prompt(question, hits), usage):
            parts.append(tok)
            yield "token", {"text": tok}
    else:
        parts.append("I don't know based on the provided documents.")
        yield "token", {"text": parts[0]}
    latency = int((time.perf_counter() - t0) * 1000)
    cost = cost_usd(chat.model, usage.tokens_in, usage.tokens_out)
    with pool.connection() as conn:                   # borrow again, only to save the result
        db.finish_query(conn, log_id, "".join(parts), usage.tokens_in, usage.tokens_out, cost, latency)
    yield "done", {"latency_ms": latency, "tokens_in": usage.tokens_in, "tokens_out": usage.tokens_out, "cost_usd": round(cost, 6)}


@app.post("/ask")
def ask(body: AskIn, tenant=Depends(get_tenant)):
    out: dict = {"answer": ""}
    for event, data in answer_events(tenant["id"], body.question, body.top_k):
        if event == "token":
            out["answer"] += data["text"]
        elif event == "sources":
            out["sources"] = data["sources"]
        else:
            out["usage"] = data
    return out


@app.post("/ask/stream")
def ask_stream(body: AskIn, tenant=Depends(get_tenant)):
    def gen():
        for event, data in answer_events(tenant["id"], body.question, body.top_k):
            yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
