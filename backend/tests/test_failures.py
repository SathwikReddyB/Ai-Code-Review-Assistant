import os
from pathlib import Path

import git
import pytest
import requests

import routes.chat
import routes.repository
from tests.conftest import register_and_login


@pytest.fixture
def action(repos_path):
    base = repos_path[: -len("/github")]
    return lambda repo_id, name: f"{base}/{repo_id}/{name}"


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """cloned_repos/ is relative to the cwd, so run each test in a temp dir."""
    monkeypatch.chdir(tmp_path)


def fake_clone(fail=False):
    def _clone(url, path, **kwargs):
        os.makedirs(path, exist_ok=True)          # git leaves a folder behind on failure too
        (Path(path) / "a.py").write_text("x = 1\n")
        if fail:
            raise git.GitCommandError("clone", 128, stderr="repository not found")
    return _clone


# ---------- clone ----------

def test_clone_success(client, auth_headers, make_repo, action, monkeypatch):
    repo_id = make_repo(auth_headers)
    monkeypatch.setattr(git.Repo, "clone_from", fake_clone())
    res = client.post(action(repo_id, "clone"), headers=auth_headers)
    assert res.status_code == 200
    assert Path(f"cloned_repos/{repo_id}").exists()


def test_clone_failure_is_a_clean_400_and_leaves_no_folder(
    client, auth_headers, make_repo, action, monkeypatch
):
    repo_id = make_repo(auth_headers)
    monkeypatch.setattr(git.Repo, "clone_from", fake_clone(fail=True))
    res = client.post(action(repo_id, "clone"), headers=auth_headers)
    assert res.status_code == 400
    assert not Path(f"cloned_repos/{repo_id}").exists()


def test_clone_twice_reports_already_cloned(client, auth_headers, make_repo, action, monkeypatch):
    repo_id = make_repo(auth_headers)
    monkeypatch.setattr(git.Repo, "clone_from", fake_clone())
    client.post(action(repo_id, "clone"), headers=auth_headers)
    res = client.post(action(repo_id, "clone"), headers=auth_headers)
    assert res.status_code == 200
    assert "already" in res.json()["message"].lower()


def test_clone_other_users_repo_is_404(client, auth_headers, make_repo, action):
    repo_id = make_repo(auth_headers)
    bob = register_and_login(client, "bob", "bob@example.com")
    assert client.post(action(repo_id, "clone"), headers=bob).status_code == 404


# ---------- index ----------

def test_index_before_clone_is_400(client, auth_headers, make_repo, action):
    repo_id = make_repo(auth_headers)
    assert client.post(action(repo_id, "index"), headers=auth_headers).status_code == 400


def test_index_success(client, auth_headers, make_repo, action, monkeypatch):
    repo_id = make_repo(auth_headers)
    monkeypatch.setattr(git.Repo, "clone_from", fake_clone())
    client.post(action(repo_id, "clone"), headers=auth_headers)
    monkeypatch.setattr(routes.repository, "index_repository", lambda path, rid: 7)
    res = client.post(action(repo_id, "index"), headers=auth_headers)
    assert res.status_code == 200
    assert res.json()["chunks_indexed"] == 7


def test_index_empty_repo_is_a_clean_400(client, auth_headers, make_repo, action, monkeypatch):
    repo_id = make_repo(auth_headers)
    monkeypatch.setattr(git.Repo, "clone_from", fake_clone())
    client.post(action(repo_id, "clone"), headers=auth_headers)

    def empty(path, rid):
        raise ValueError("No indexable files found")

    monkeypatch.setattr(routes.repository, "index_repository", empty)
    res = client.post(action(repo_id, "index"), headers=auth_headers)
    assert res.status_code == 400


# ---------- chat ----------

def ask(client, headers, repo_id, question="what is this?"):
    return client.post("/api/chat/", json={"repo_id": repo_id, "question": question}, headers=headers)


def test_chat_empty_question_is_400(client, auth_headers, make_repo):
    repo_id = make_repo(auth_headers, indexed=True)
    assert ask(client, auth_headers, repo_id, question="   ").status_code == 400


@pytest.mark.parametrize("error", [requests.ConnectionError("down"), requests.Timeout("slow")])
def test_chat_model_down_or_slow_is_503(client, auth_headers, make_repo, monkeypatch, error):
    repo_id = make_repo(auth_headers, indexed=True)

    def boom(rid, q):
        raise error

    monkeypatch.setattr(routes.chat, "ask_repository", boom)
    assert ask(client, auth_headers, repo_id).status_code == 503


def test_chat_missing_index_files_is_409(client, auth_headers, make_repo, monkeypatch):
    repo_id = make_repo(auth_headers, indexed=True)

    def missing(rid, q):
        raise FileNotFoundError("vector_store/1.index")

    monkeypatch.setattr(routes.chat, "ask_repository", missing)
    assert ask(client, auth_headers, repo_id).status_code == 409