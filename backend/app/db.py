"""Database schema and data access. Every query that touches tenant data filters on tenant_id."""
from __future__ import annotations

import hashlib
import secrets
import uuid

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, row_factory=dict_row, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS tenants (
            id uuid PRIMARY KEY,
            name text NOT NULL,
            api_key_hash text UNIQUE NOT NULL,
            created_at timestamptz DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS documents (
            id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            title text NOT NULL,
            created_at timestamptz DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            ord int NOT NULL,
            heading text,
            content text NOT NULL,
            embedding vector({dim}) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(heading,'') || ' ' || content)) STORED
        );
        CREATE INDEX IF NOT EXISTS chunks_tenant_idx ON chunks (tenant_id);
        CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
        CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
        CREATE TABLE IF NOT EXISTS query_logs (
            id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            question text NOT NULL,
            answer text,
            chunk_ids bigint[],
            model text,
            tokens_in int,
            tokens_out int,
            cost_usd numeric(12,6),
            latency_ms int,
            created_at timestamptz DEFAULT now()
        );
        """
    )


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def create_tenant(conn: psycopg.Connection, name: str) -> tuple[str, str]:
    """Create a tenant and return (tenant_id, api_key). Only the hash of the key is stored."""
    tid = str(uuid.uuid4())
    key = "gr_" + secrets.token_urlsafe(24)
    conn.execute("INSERT INTO tenants (id, name, api_key_hash) VALUES (%s, %s, %s)", (tid, name, hash_key(key)))
    return tid, key


def tenant_for_key(conn: psycopg.Connection, api_key: str) -> dict | None:
    return conn.execute("SELECT id, name FROM tenants WHERE api_key_hash = %s", (hash_key(api_key),)).fetchone()


def add_document(conn, tenant_id: str, title: str, chunks, embeddings) -> str:
    doc_id = str(uuid.uuid4())
    with conn.transaction():
        conn.execute("INSERT INTO documents (id, tenant_id, title) VALUES (%s, %s, %s)", (doc_id, tenant_id, title))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (tenant_id, document_id, ord, heading, content, embedding) VALUES (%s,%s,%s,%s,%s,%s)",
                [(tenant_id, doc_id, c.ord, c.heading, c.content, e) for c, e in zip(chunks, embeddings)],
            )
    return doc_id


def list_documents(conn, tenant_id: str) -> list[dict]:
    return conn.execute(
        """SELECT d.id, d.title, d.created_at, count(c.id) AS chunks
           FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
           WHERE d.tenant_id = %s GROUP BY d.id ORDER BY d.created_at DESC""",
        (tenant_id,),
    ).fetchall()


def delete_document(conn, tenant_id: str, doc_id: str) -> bool:
    cur = conn.execute("DELETE FROM documents WHERE id = %s AND tenant_id = %s", (doc_id, tenant_id))
    return cur.rowcount > 0


def usage_summary(conn, tenant_id: str) -> dict:
    return conn.execute(
        """SELECT count(*) AS queries, coalesce(sum(cost_usd),0)::float AS cost_usd,
                  coalesce(avg(latency_ms),0)::int AS avg_latency_ms,
                  coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),0)::int AS p95_latency_ms
           FROM query_logs WHERE tenant_id = %s""",
        (tenant_id,),
    ).fetchone()


def start_query(conn, tenant_id: str, question: str, chunk_ids: list[int], model: str) -> int:
    """Log before generating. A row with no latency is a query the user abandoned."""
    return conn.execute(
        "INSERT INTO query_logs (tenant_id, question, chunk_ids, model) VALUES (%s,%s,%s,%s) RETURNING id",
        (tenant_id, question, chunk_ids, model),
    ).fetchone()["id"]


def finish_query(conn, log_id: int, answer: str, tokens_in: int, tokens_out: int, cost: float, latency_ms: int) -> None:
    conn.execute(
        "UPDATE query_logs SET answer=%s, tokens_in=%s, tokens_out=%s, cost_usd=%s, latency_ms=%s WHERE id=%s",
        (answer, tokens_in, tokens_out, cost, latency_ms, log_id),
    )
