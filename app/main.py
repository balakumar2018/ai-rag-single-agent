import os
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

from app.agent import agent

app = FastAPI(title="Secure RAG Agent")

API_KEY = os.environ["APP_API_KEY"]


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.post("/ask")
def ask(
    request: QuestionRequest,
    x_api_key: str = Header(default="")
):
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

        return {"answer": result["answer"]}

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )