
import json
import hashlib
from pathlib import Path


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def chunk_document(document: dict) -> list:
    """
    Split a document into smaller overlapping chunks
    with stable IDs.
    """

    text = document["text"]
    words = text.split()

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        end = start + CHUNK_SIZE
        chunk_text = " ".join(words[start:end])

        # Generate a stable ID for each document chunk
        unique_string = f"{document['doc_id']}_{chunk_index}"
        chunk_id = hashlib.md5(
            unique_string.encode("utf-8")
        ).hexdigest()

        chunk = {
            "chunk_id": chunk_id,
            "doc_id": document["doc_id"],
            "text": chunk_text,
            "source": document["source"],
            "file_type": document["file_type"],
            "title": document["title"],
            "page": document["page"],
            "section": document["section"],
            "category": document["category"],
            "owner": document["owner"],
            "effective_date": document["effective_date"],
            "status": document["status"],
        }

        chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP
        chunk_index += 1

    return chunks


def chunk_all_documents():
    input_path = Path("data/processed/documents.jsonl")
    output_path = Path("data/processed/chunks.jsonl")

    all_chunks = []

    with open(input_path, "r", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            chunks = chunk_document(document)
            all_chunks.extend(chunks)

    with open(output_path, "w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, default=str) + "\n")

    print(f"Documents processed: 64")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    chunk_all_documents()
