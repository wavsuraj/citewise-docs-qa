import os

import pytest

os.environ.setdefault("DATABASE_URL", os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/groundedrag_test"))
os.environ["CHAT_PROVIDER"] = "fake"
os.environ["EMBED_PROVIDER"] = "fake"
os.environ["ADMIN_TOKEN"] = "test-admin"


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def make_tenant(client):
    def _make(name="acme"):
        r = client.post("/admin/tenants", json={"name": name}, headers={"X-Admin-Token": "test-admin"})
        assert r.status_code == 201
        return {"X-API-Key": r.json()["api_key"]}

    return _make
