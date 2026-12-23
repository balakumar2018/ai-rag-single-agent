import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from app.agent import agent

app = FastAPI(title="Secure RAG Agent")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

API_KEY = os.getenv("APP_API_KEY")

# Serve static files only when the directory exists
if STATIC_DIR.is_dir():
    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static"
    )


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"

    if index_file.is_file():
        return FileResponse(str(index_file))

    return {"status": "running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000
    )


@app.post("/ask")
def ask(
    request: QuestionRequest,
    x_api_key: str = Header(default="")
):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured"
        )

    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )

    try:
        result = agent.invoke({
            "question": request.question,
            "context": "",
            "answer": ""
        })

        return {
            "answer": result["answer"]
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )