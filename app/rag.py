from pathlib import Path
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(timeout=30, max_retries=2)

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "chroma_db"

db = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = db.get_or_create_collection("documents")


def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def search(question):
    results = collection.query(
        query_embeddings=[embed(question)],
        n_results=3
    )

    return results["documents"][0]