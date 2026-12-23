from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection("documents")

print("Database:", DB_PATH)
print("Total chunks:", collection.count())

results = collection.get(
    include=["documents", "metadatas"]
)

for document, metadata in zip(
    results["documents"],
    results["metadatas"]
):
    print("\nDocument:", document)
    print("Metadata:", metadata)