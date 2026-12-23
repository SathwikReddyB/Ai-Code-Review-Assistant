import routes.chat
from tests.conftest import register_and_login


def test_add_repo_requires_auth(client, repos_path):
    res = client.post(repos_path, json={"github_url": "https://github.com/pallets/flask"})
    assert res.status_code == 401


def test_add_repo_rejects_bad_url(client, auth_headers, repos_path):
    res = client.post(repos_path, json={"github_url": "https://evil.com/x/y"}, headers=auth_headers)
    assert res.status_code == 400


def test_chat_requires_auth(client):
    res = client.post("/api/chat/", json={"repo_id": 1, "question": "hi"})
    assert res.status_code == 401


def test_chat_repo_not_found(client, auth_headers):
    res = client.post("/api/chat/", json={"repo_id": 999, "question": "hi"}, headers=auth_headers)
    assert res.status_code == 404


def test_chat_repo_not_indexed(client, auth_headers, make_repo):
    repo_id = make_repo(auth_headers, indexed=False)
    res = client.post("/api/chat/", json={"repo_id": repo_id, "question": "hi"}, headers=auth_headers)
    assert res.status_code == 400


def test_chat_indexed_repo_answers(client, auth_headers, make_repo, monkeypatch):
    repo_id = make_repo(auth_headers, indexed=True)
    monkeypatch.setattr(routes.chat, "ask_repository", lambda rid, q: f"answer for {rid}")
    res = client.post("/api/chat/", json={"repo_id": repo_id, "question": "hi"}, headers=auth_headers)
    assert res.status_code == 200
    assert res.json()["answer"] == f"answer for {repo_id}"


def test_chat_other_users_repo_is_404(client, auth_headers, make_repo):
    repo_id = make_repo(auth_headers, indexed=True)
    bob = register_and_login(client, "bob", "bob@example.com")
    res = client.post("/api/chat/", json={"repo_id": repo_id, "question": "hi"}, headers=bob)
    assert res.status_code == 404