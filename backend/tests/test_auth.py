from tests.conftest import register_and_login

USER = {"username": "alice", "email": "alice@example.com", "password": "pass1234"}


def test_register_ok(client):
    res = client.post("/api/auth/register", json=USER)
    assert res.status_code == 200
    assert "user_id" in res.json()


def test_register_duplicate_email(client):
    client.post("/api/auth/register", json=USER)
    res = client.post("/api/auth/register", json={**USER, "username": "other"})
    assert res.status_code == 400


def test_register_duplicate_username(client):
    client.post("/api/auth/register", json=USER)
    res = client.post("/api/auth/register", json={**USER, "email": "other@example.com"})
    assert res.status_code == 400


def test_login_ok(client):
    client.post("/api/auth/register", json=USER)
    res = client.post("/api/auth/login", json={"email": USER["email"], "password": USER["password"]})
    assert res.status_code == 200
    assert res.json()["token_type"] == "bearer"


def test_login_wrong_password(client):
    client.post("/api/auth/register", json=USER)
    res = client.post("/api/auth/login", json={"email": USER["email"], "password": "wrong"})
    assert res.status_code == 401


def test_me_requires_token(client):
    assert client.get("/api/auth/me").status_code == 401


def test_me_returns_user(client):
    headers = register_and_login(client)
    res = client.get("/api/auth/me", headers=headers)
    assert res.status_code == 200
    assert res.json()["email"] == USER["email"]