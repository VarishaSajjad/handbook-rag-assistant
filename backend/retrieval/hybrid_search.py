
from backend.retrieval.semantic_search import semantic_search
from backend.retrieval.bm25_search import bm25_search

RRF_K = 60


def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    # Retrieve results from both search methods
    semantic_results = semantic_search(query, top_k=top_k)
    bm25_results = bm25_search(query, top_k=top_k)

    # Store combined scores using chunk text as the key
    fused_results = {}

    # Process semantic search rankings
    for rank, result in enumerate(semantic_results, start=1):
        text = result["text"]

        if text not in fused_results:
            fused_results[text] = {
                "text": text,
                "metadata": result["metadata"],
                "rrf_score": 0.0
            }

        fused_results[text]["rrf_score"] += 1 / (RRF_K + rank)

    # Process BM25 search rankings
    for rank, result in enumerate(bm25_results, start=1):
        text = result["text"]

        if text not in fused_results:
            fused_results[text] = {
                "text": text,
                "metadata": result["metadata"],
                "rrf_score": 0.0
            }

        fused_results[text]["rrf_score"] += 1 / (RRF_K + rank)

    # Sort by combined RRF score
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]


if __name__ == "__main__":
    question = "Can employees work from home?"

    results = hybrid_search(question)

    for i, result in enumerate(results):
        print(f"\nResult {i + 1}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Category: {result['metadata']['category']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Text: {result['text'][:500]}")
