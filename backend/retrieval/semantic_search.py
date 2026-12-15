
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_PATH = "data/chroma_db"
COLLECTION_NAME = "handbook_documents"

# Load the model once instead of reloading it for every query
model = None


def get_model():
    global model

    if model is None:
        print("Loading embedding model...")
        model = SentenceTransformer(MODEL_NAME)

    return model


def semantic_search(query: str, top_k: int = 5) -> list[dict]:
    if not query.strip():
        return []

    # Convert question into an embedding
    embedding_model = get_model()

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Connect to ChromaDB
    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    if collection.count() == 0:
        return []

    # Search for similar document chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    # Convert ChromaDB results into a list of dictionaries
    matches = []

    for i, document in enumerate(results["documents"][0]):
        matches.append({
            "text": document,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return matches


if __name__ == "__main__":
    question = "Can employees work from home?"

    results = semantic_search(question)

    for i, result in enumerate(results):
        print(f"\nResult {i + 1}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Category: {result['metadata']['category']}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Text: {result['text'][:500]}")
