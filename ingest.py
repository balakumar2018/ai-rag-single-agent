from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from app.rag import collection, embed

DATA_DIR = Path("data")
CHUNK_SIZE = 1000
OVERLAP = 150


def chunk_text(text):
    step = CHUNK_SIZE - OVERLAP

    return [
        text[i:i + CHUNK_SIZE]
        for i in range(0, len(text), step)
    ]


def ingest():
    for file in DATA_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8")

        for index, chunk in enumerate(chunk_text(text)):
            if not chunk.strip():
                continue

            collection.upsert(
                ids=[f"{file.name}-{index}"],
                embeddings=[embed(chunk)],
                documents=[chunk],
                metadatas=[{"source": file.name}]
            )

        print(f"Indexed: {file.name}")


if __name__ == "__main__":
    ingest()