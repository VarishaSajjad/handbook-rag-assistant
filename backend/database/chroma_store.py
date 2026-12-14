
import chromadb
import json
from pathlib import Path

def store_embeddings():
    input_path = Path("data/processed/embeddings.jsonl")

    # Create a local persistent ChromaDB database
    client = chromadb.PersistentClient(path="data/chroma_db")

    # Create or access our collection
    collection = client.get_or_create_collection(
        name="handbook_documents",
        metadata={"hnsw:space": "cosine"}
    )

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    with open(input_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            ids.append(record["chunk_id"])
            documents.append(record["text"])
            embeddings.append(record["embedding"])

            metadatas.append({
                key: str(record[key]) if record.get(key) is not None else ""
                for key in [
                    "doc_id", "source", "file_type", "title",
                    "page", "section", "category", "owner",
                    "effective_date", "status"
                ]
            })

    # Insert embeddings and their metadata
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Embeddings stored successfully!")
    print("Total records:", collection.count())


if __name__ == "__main__":
    store_embeddings()
