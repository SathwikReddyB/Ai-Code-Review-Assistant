from fastapi import FastAPI
from routes.auth import router as auth_router
from routes.repository import router as repo_router
from routes.chat import router as chat_router
from database import Base, engine
import models.user
import models.repository
import os
from fastapi.staticfiles import StaticFiles

Base.metadata.create_all(bind=engine)

app = FastAPI()

app.include_router(
    auth_router,
    prefix="/api/auth",
    tags=["Authentication"]
)

app.include_router(
    repo_router,
    prefix="/api/repos",
    tags=["Repositories"]
)

app.include_router(
    chat_router,
    prefix="/api/chat",
    tags=["Chat"]
)

app.mount(
    "/ui",
    StaticFiles(
        directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"),
        html=True,
    ),
    name="ui",
)