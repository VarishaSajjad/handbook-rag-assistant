
import json
from pathlib import Path

from backend.ingestion.loader import (
    load_markdown,
    load_pdf,
    load_docx,
    load_csv,
    load_txt,
    load_html,
)


DATA_DIR = Path("data/raw/corpus")
MANIFEST_PATH = DATA_DIR / "manifest.json"

LOADERS = {
    ".md": load_markdown,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".txt": load_txt,
    ".html": load_html,
}


def ingest_all_documents():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    all_documents = []
    errors = []

    for item in manifest["documents"]:
        file_path = DATA_DIR / item["path"]

        try:
            loader = LOADERS.get(file_path.suffix.lower())

            if loader is None:
                raise ValueError("Unsupported file format")

            result = loader(file_path, item)

            if isinstance(result, list):
                all_documents.extend(result)
            else:
                all_documents.append(result)

            print(f"Processed: {file_path.name}")

        except Exception as error:
            errors.append({
                "file": str(file_path),
                "error": str(error)
            })
            print(f"Failed: {file_path.name} - {error}")

    print("\nIngestion complete")
    print(f"Documents/records extracted: {len(all_documents)}")
    print(f"Errors: {len(errors)}")

    return all_documents, errors

if __name__ == "__main__":
    documents, errors = ingest_all_documents()

    output_path = Path("data/processed/documents.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, default=str) + "\n")

    print(f"Saved extracted documents to: {output_path}")