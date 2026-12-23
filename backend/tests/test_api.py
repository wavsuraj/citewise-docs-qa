import json

DOC = """# Refunds

Monthly plans can be refunded within 14 days of the first payment.

# Security

All data is encrypted at rest with AES-256."""


def test_requires_api_key(client):
    assert client.get("/documents").status_code == 422
    assert client.get("/documents", headers={"X-API-Key": "nope"}).status_code == 401


def test_admin_token_required(client):
    r = client.post("/admin/tenants", json={"name": "x"}, headers={"X-Admin-Token": "wrong"})
    assert r.status_code == 403


def test_ingest_and_ask_with_citation(client, make_tenant):
    h = make_tenant()
    r = client.post("/documents", json={"title": "Policy", "text": DOC}, headers=h)
    assert r.status_code == 201 and r.json()["chunks"] == 2
    r = client.post("/ask", json={"question": "Which encryption is used at rest?"}, headers=h)
    body = r.json()
    assert "AES-256" in body["answer"] and "[1]" in body["answer"]
    assert body["sources"][0]["title"] == "Policy"
    assert body["usage"]["latency_ms"] >= 0
    assert client.get("/usage", headers=h).json()["queries"] == 1


def test_tenants_are_isolated(client, make_tenant):
    a, b = make_tenant("a"), make_tenant("b")
    client.post("/documents", json={"title": "Secret", "text": "The launch code is pineapple."}, headers=a)
    r = client.post("/ask", json={"question": "What is the launch code?"}, headers=b)
    assert r.json()["sources"] == []
    assert "pineapple" not in r.json()["answer"]
    assert client.get("/documents", headers=b).json() == []
    doc_id = client.get("/documents", headers=a).json()[0]["id"]
    assert client.delete(f"/documents/{doc_id}", headers=b).status_code == 404


def test_stream_emits_sources_tokens_done(client, make_tenant):
    h = make_tenant()
    client.post("/documents", json={"title": "Policy", "text": DOC}, headers=h)
    with client.stream("POST", "/ask/stream", json={"question": "How long is the refund window?"}, headers=h) as r:
        events = [line.split(": ", 1)[1] for line in r.iter_lines() if line.startswith("event: ")]
    assert events[0] == "sources" and events[-1] == "done" and "token" in events


def test_upload_text_file(client, make_tenant):
    h = make_tenant()
    r = client.post("/documents/upload", files={"file": ("notes.md", DOC.encode(), "text/markdown")}, headers=h)
    assert r.status_code == 201
    assert client.get("/documents", headers=h).json()[0]["title"] == "notes.md"


def test_full_text_search_matches_natural_questions(client, make_tenant):
    from app import main
    from app.retrieval import full_text_ids

    h = make_tenant("fts")
    client.post("/documents", json={"title": "Runbook", "text": "Acknowledge a SEV1 page within 5 minutes."}, headers=h)
    with main.pool.connection() as conn:
        tenant = str(main.db.tenant_for_key(conn, h["X-API-Key"])["id"])
        assert full_text_ids(conn, tenant, "How quickly must on-call respond to a SEV1 incident?", 20)
        assert full_text_ids(conn, tenant, "page -SEV1", 20) == []  # exclusions still work


def test_answer_holds_no_connection_while_streaming_and_is_logged_first(client, make_tenant):
    from app import main

    h = make_tenant("stream")
    client.post("/documents", json={"title": "Policy", "text": DOC}, headers=h)
    with main.pool.connection() as conn:
        tenant = str(main.db.tenant_for_key(conn, h["X-API-Key"])["id"])
    events = main.answer_events(tenant, "How long is the refund window?", None)
    assert next(events)[0] == "sources" and next(events)[0] == "token"
    stats = main.pool.get_stats()
    assert stats["pool_available"] == stats["pool_size"]  # everything is back in the pool mid-answer
    events.close()  # the user closes the tab
    assert client.get("/usage", headers=h).json()["queries"] == 1
