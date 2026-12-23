import os
import sys
import tempfile
import types

# Must run before the app is imported: database.py builds its engine at import.
_db_file = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_db_file}"
os.environ.setdefault("SECRET_KEY", "test-secret")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret")


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


# Keep the heavy ML imports (torch, faiss, sentence-transformers) out of tests.
_stub("services.chat.repo_chat", ask_repository=lambda repo_id, question: "stub answer")
_stub("services.indexing.index_repository", index_repository=lambda path, repo_id: None)

import pytest
from fastapi.testclient import TestClient

from database import Base, SessionLocal, engine
from main import app
from models.repository import Repository


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def register_and_login(client, username="alice", email="alice@example.com", password="pass1234"):
    client.post("/api/auth/register", json={
        "username": username, "email": email, "password": password,
    })
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


@pytest.fixture
def auth_headers(client):
    return register_and_login(client)


@pytest.fixture
def repos_path():
    return next(r.path for r in app.routes if getattr(r, "path", "").endswith("/github"))


@pytest.fixture
def make_repo(client, repos_path):
    """Create a repo through the API, then set its indexed flag directly."""
    def _make(headers, indexed=False):
        res = client.post(
            repos_path,
            json={"github_url": "https://github.com/pallets/flask"},
            headers=headers,
        )
        assert res.status_code == 200, res.text
        db = SessionLocal()
        try:
            repo = db.query(Repository).order_by(Repository.id.desc()).first()
            repo.indexed = indexed
            db.commit()
            return repo.id
        finally:
            db.close()
    return _make