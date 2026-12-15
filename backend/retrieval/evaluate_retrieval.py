
import json
from pathlib import Path

from backend.retrieval.semantic_search import semantic_search
from backend.retrieval.bm25_search import bm25_search
from backend.retrieval.hybrid_search import hybrid_search

QUESTIONS_PATH = Path("data/evaluation/retrieval_questions.json")
TOP_K = 5


def calculate_recall_at_k(results, relevant_doc_ids):
    retrieved_ids = {
        result["metadata"]["doc_id"]
        for result in results[:TOP_K]
    }

    relevant_ids = set(relevant_doc_ids)

    if not relevant_ids:
        return 0.0

    return len(retrieved_ids & relevant_ids) / len(relevant_ids)


def calculate_mrr(results, relevant_doc_ids):
    relevant_ids = set(relevant_doc_ids)

    for rank, result in enumerate(results, start=1):
        doc_id = result["metadata"]["doc_id"]

        if doc_id in relevant_ids:
            return 1 / rank

    return 0.0


def evaluate_method(name, search_function, questions):
    recall_scores = []
    mrr_scores = []

    print(f"\n{'=' * 50}")
    print(f"Evaluating {name}")
    print(f"{'=' * 50}")

    for item in questions:
        question = item["question"]
        relevant_doc_ids = item["relevant_doc_ids"]

        results = search_function(question, top_k=TOP_K)

        recall = calculate_recall_at_k(
            results, relevant_doc_ids
        )

        mrr = calculate_mrr(
            results, relevant_doc_ids
        )

        recall_scores.append(recall)
        mrr_scores.append(mrr)

        print(f"\nQuestion: {question}")
        print(f"Expected documents: {relevant_doc_ids}")
        print(
            "Retrieved documents:",
            [r["metadata"]["doc_id"] for r in results]
        )
        print(f"Recall@{TOP_K}: {recall:.2f}")
        print(f"MRR: {mrr:.2f}")

    average_recall = sum(recall_scores) / len(recall_scores)
    average_mrr = sum(mrr_scores) / len(mrr_scores)

    print(f"\n{name} Overall Results")
    print(f"Average Recall@{TOP_K}: {average_recall:.4f}")
    print(f"Average MRR: {average_mrr:.4f}")

    return {
        "method": name,
        "recall_at_5": average_recall,
        "mrr": average_mrr
    }


def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    methods = [
        ("Semantic Search", semantic_search),
        ("BM25 Search", bm25_search),
        ("Hybrid Search", hybrid_search)
    ]

    summary = []

    for name, search_function in methods:
        result = evaluate_method(
            name, search_function, questions
        )
        summary.append(result)

    print("\n" + "=" * 50)
    print("FINAL COMPARISON")
    print("=" * 50)

    for result in summary:
        print(
            f"{result['method']}: "
            f"Recall@5 = {result['recall_at_5']:.4f}, "
            f"MRR = {result['mrr']:.4f}"
        )


if __name__ == "__main__":
    main()
