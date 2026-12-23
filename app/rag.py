import os
from pathlib import Path

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(timeout=30, max_retries=2)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "chroma_db"

# Local: Persistent storage
# Vercel: Temporary in-memory storage
if os.getenv("VERCEL"):
    db = chromadb.EphemeralClient()
else:
    db = chromadb.PersistentClient(path=str(DB_PATH))

collection = db.get_or_create_collection("documents")


def embed(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


def search(question: str):
    # Avoid querying an empty collection
    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[embed(question)],
        n_results=min(3, collection.count())
    )

    return results["documents"][0]