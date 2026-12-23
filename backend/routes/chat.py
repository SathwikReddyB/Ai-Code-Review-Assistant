from fastapi import APIRouter
from fastapi import Depends
from sqlalchemy.orm import Session

from database import get_db

from models.repository import Repository

from schemas.chat import ChatRequest

from routes.auth import get_current_user

from services.chat.repo_chat import ask_repository

from fastapi import APIRouter, Depends, HTTPException

import requests

router = APIRouter()

@router.post("/")
def chat_with_repo(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
            
    repo = db.query(Repository).filter(
        Repository.id == request.repo_id,
        Repository.user_id == current_user.id
    ).first()

    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    if not repo.indexed:
        raise HTTPException(status_code=400, detail="Repository is not indexed yet")

    try:
        answer = ask_repository(
            repo.id,
            request.question
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=409,
            detail="Index files are missing. Re-index the repository."
        )
    except requests.RequestException:
        raise HTTPException(
            status_code=503,
            detail="The language model is unavailable. Is Ollama running?"
        )

    return {
        "answer": answer
    }