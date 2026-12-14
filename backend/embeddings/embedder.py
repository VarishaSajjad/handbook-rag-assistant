
from sentence_transformers import SentenceTransformer
import json
from pathlib import Path

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def generate_embeddings():
    input_path = Path("data/processed/chunks.jsonl")
    output_path = Path("data/processed/embeddings.jsonl")

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    chunks = []

    with open(input_path, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    texts = [chunk["text"] for chunk in chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        for chunk, vector in zip(chunks, vectors):
            record = {
                **chunk,
                "embedding": vector.tolist()
            }

            file.write(json.dumps(record) + "\n")

    print(f"Embeddings generated: {len(vectors)}")
    print(f"Vector dimensions: {len(vectors[0])}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    generate_embeddings()
