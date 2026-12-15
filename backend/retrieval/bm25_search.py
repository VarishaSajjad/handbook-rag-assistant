
import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

CHUNKS_PATH = Path("data/processed/chunks.jsonl")

STOP_WORDS = {
    "can", "from", "the", "a", "an", "is", "are",
    "to", "of", "in", "on", "for", "and", "or",
    "do", "does", "what", "how", "where", "when",
    "who", "with", "this", "that"
}


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase words and remove stop words."""
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def bm25_search(query: str, top_k: int = 5) -> list[dict]:
    # Load document chunks
    chunks = []

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    if not chunks:
        return []

    # Tokenize all document chunks
    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_corpus)

    # Tokenize the user's question
    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    # Calculate BM25 scores
    scores = bm25.get_scores(tokenized_query)

    # Rank chunks by score
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for index in ranked_indexes:
        results.append({
            "text": chunks[index]["text"],
            "metadata": {
                "doc_id": chunks[index]["doc_id"],
                "source": chunks[index]["source"],
                "category": chunks[index]["category"],
                "title": chunks[index]["title"]
            },
            "score": float(scores[index])
        })

    return results


if __name__ == "__main__":
    question = "Can employees work from home?"

    results = bm25_search(question)

    for i, result in enumerate(results):
        print(f"\nResult {i + 1}")
        print(f"Document ID: {result['metadata']['doc_id']}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Category: {result['metadata']['category']}")
        print(f"BM25 Score: {result['score']:.4f}")
        print(f"Text: {result['text'][:500]}")
