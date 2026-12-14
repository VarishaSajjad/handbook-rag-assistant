
from pathlib import Path
import re
import yaml


def load_markdown(file_path: Path, metadata: dict | None = None) -> dict:
    """
    Read a Markdown file and extract its content and YAML metadata.
    """

    # Read the complete file
    raw_text = file_path.read_text(encoding="utf-8").strip()

    if not raw_text:
        raise ValueError(f"Document is empty: {file_path}")

    # Extract YAML front matter between --- markers
    document_metadata = {}

    match = re.match(
        r"^---\s*\n(.*?)\n---\s*\n?(.*)$",
        raw_text,
        re.DOTALL
    )

    if match:
        yaml_text = match.group(1)
        raw_text = match.group(2).strip()

        document_metadata = yaml.safe_load(yaml_text) or {}

    # Combine metadata passed by the caller with file metadata
    metadata = {**document_metadata, **(metadata or {})}

    # Extract the first Markdown heading as the title
    heading_match = re.search(r"^#\s+(.+)$", raw_text, re.MULTILINE)

    title = (
        metadata.get("title")
        or (heading_match.group(1).strip() if heading_match else file_path.stem)
    )

    # Create the standardized document record
    document = {
        "doc_id": metadata.get("doc_id", file_path.stem),
        "text": raw_text,
        "source": file_path.name,
        "file_type": "md",
        "title": title,
        "page": None,
        "section": None,
        "category": metadata.get("category"),
        "owner": metadata.get("owner"),
        "effective_date": metadata.get("effective_date"),
        "status": metadata.get("status"),
        "source_location": str(file_path),
    }

    return document


import fitz


def load_pdf(file_path: Path, metadata: dict | None = None) -> list:
    """
    Read a PDF and extract its text page by page.
    """

    metadata = metadata or {}
    documents = []

    pdf = fitz.open(file_path)

    if len(pdf) == 0:
        raise ValueError(f"PDF contains no pages: {file_path}")

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text").strip()

        if not text:
            continue

        document = {
            "doc_id": metadata.get("doc_id", file_path.stem),
            "text": text,
            "source": file_path.name,
            "file_type": "pdf",
            "title": metadata.get("title", file_path.stem),
            "page": page_number,
            "section": None,
            "category": metadata.get("category"),
            "owner": metadata.get("owner"),
            "effective_date": metadata.get("effective_date"),
            "status": metadata.get("status"),
            "source_location": str(file_path),
        }

        documents.append(document)

    pdf.close()

    return documents


from docx import Document
from bs4 import BeautifulSoup


def load_docx(file_path: Path, metadata: dict | None = None) -> dict:
    metadata = metadata or {}
    doc = Document(file_path)

    text = "\n".join(
        paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()
    )

    if not text:
        raise ValueError(f"DOCX is empty: {file_path}")

    return {
        "doc_id": metadata.get("doc_id", file_path.stem),
        "text": text,
        "source": file_path.name,
        "file_type": "docx",
        "title": metadata.get("title", file_path.stem),
        "page": None,
        "section": None,
        "category": metadata.get("category"),
        "owner": metadata.get("owner"),
        "effective_date": metadata.get("effective_date"),
        "status": metadata.get("status"),
        "source_location": str(file_path),
    }


def load_txt(file_path: Path, metadata: dict | None = None) -> dict:
    metadata = metadata or {}
    text = file_path.read_text(encoding="utf-8").strip()

    if not text:
        raise ValueError(f"TXT is empty: {file_path}")

    return {
        "doc_id": metadata.get("doc_id", file_path.stem),
        "text": text,
        "source": file_path.name,
        "file_type": "txt",
        "title": metadata.get("title", file_path.stem),
        "page": None,
        "section": None,
        "category": metadata.get("category"),
        "owner": metadata.get("owner"),
        "effective_date": metadata.get("effective_date"),
        "status": metadata.get("status"),
        "source_location": str(file_path),
    }


def load_html(file_path: Path, metadata: dict | None = None) -> dict:
    metadata = metadata or {}
    html = file_path.read_text(encoding="utf-8")

    soup = BeautifulSoup(html, "html.parser")

    title = (
        metadata.get("title")
        or (soup.title.get_text(strip=True) if soup.title else file_path.stem)
    )

    text = soup.get_text(separator="\n", strip=True)

    if not text:
        raise ValueError(f"HTML is empty: {file_path}")

    return {
        "doc_id": metadata.get("doc_id", file_path.stem),
        "text": text,
        "source": file_path.name,
        "file_type": "html",
        "title": title,
        "page": None,
        "section": None,
        "category": metadata.get("category"),
        "owner": metadata.get("owner"),
        "effective_date": metadata.get("effective_date"),
        "status": metadata.get("status"),
        "source_location": str(file_path),
    }

import pandas as pd


def load_csv(file_path: Path, metadata: dict | None = None) -> dict:
    metadata = metadata or {}

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(f"CSV is empty: {file_path}")

    text = (
        f"Table: {metadata.get('title', file_path.stem)}\n"
        f"Columns: {', '.join(df.columns.astype(str))}\n"
        + df.to_string(index=False)
    )

    return {
        "doc_id": metadata.get("doc_id", file_path.stem),
        "text": text,
        "source": file_path.name,
        "file_type": "csv",
        "title": metadata.get("title", file_path.stem),
        "page": None,
        "section": "CSV Table",
        "category": metadata.get("category"),
        "owner": metadata.get("owner"),
        "effective_date": metadata.get("effective_date"),
        "status": metadata.get("status"),
        "source_location": str(file_path),
    }
