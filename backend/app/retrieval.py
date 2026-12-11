"""Hybrid retrieval: vector similarity and full-text search, merged with reciprocal rank fusion."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    id: int
    document_id: str
    title: str
    heading: str | None
    content: str
    score: float


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve(conn, tenant_id: str, query: str, query_vec: list[float], top_k: int = 5, pool: int = 20) -> list[Hit]:
    import numpy as np

    vec = np.array(query_vec, dtype=np.float32)
    vector_ids = [
        r["id"]
        for r in conn.execute(
            "SELECT id FROM chunks WHERE tenant_id = %s ORDER BY embedding <=> %s LIMIT %s",
            (tenant_id, vec, pool),
        ).fetchall()
    ]
    text_ids = [
        r["id"]
        for r in conn.execute(
            """SELECT id FROM chunks, websearch_to_tsquery('english', %s) q
               WHERE tenant_id = %s AND tsv @@ q
               ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s""",
            (query, tenant_id, pool),
        ).fetchall()
    ]
    scores = rrf([vector_ids, text_ids])
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    if not best:
        return []
    rows = conn.execute(
        """SELECT c.id, c.document_id, d.title, c.heading, c.content
           FROM chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.tenant_id = %s AND c.id = ANY(%s)""",
        (tenant_id, best),
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return [
        Hit(id=i, document_id=str(by_id[i]["document_id"]), title=by_id[i]["title"], heading=by_id[i]["heading"],
            content=by_id[i]["content"], score=round(scores[i], 5))
        for i in best if i in by_id
    ]
