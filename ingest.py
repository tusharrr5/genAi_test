"""PDF ingestion, page-aware chunking, and local ChromaDB persistence."""

import argparse
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import (
    CHROMA_COLLECTION,
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
)


def extract_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract text page by page from a PDF with 1-based page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"Expected a PDF file path, got: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": idx, "text": text})
    return pages


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split each page into overlapping chunks while preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n- ", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for page_item in pages:
        page_num = page_item["page"]
        splits = splitter.split_text(page_item["text"])
        for chunk_idx, chunk_text in enumerate(splits, start=1):
            chunk_id = f"p{page_num:03d}_c{chunk_idx:02d}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "page": page_num,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_idx,
                    },
                }
            )
    return chunks


def get_embedding_function(model_name: str = EMBEDDING_MODEL):
    """Return the shared SentenceTransformer embedding function for ChromaDB."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name
    )


def ingest_pdf(
    pdf_path: Path,
    db_dir: Path = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION,
    embedding_model: str = EMBEDDING_MODEL,
    reset: bool = True,
) -> dict[str, int]:
    """Ingest a PDF into a persistent local ChromaDB collection."""
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No extractable text found in PDF: {pdf_path}")

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    embed_fn = get_embedding_function(embedding_model)

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine", "source_pdf": pdf_path.name},
    )

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    return {
        "pages": len(pages),
        "chunks": len(chunks),
        "collection_count": collection.count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest a technical manual PDF into local ChromaDB."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
        help="Path to the PDF file to ingest.",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=CHROMA_DB_DIR,
        help=f"ChromaDB persistence directory (default: {CHROMA_DB_DIR}).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=CHROMA_COLLECTION,
        help=f"ChromaDB collection name (default: {CHROMA_COLLECTION}).",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Upsert into existing collection instead of recreating it.",
    )
    args = parser.parse_args()

    stats = ingest_pdf(
        pdf_path=args.pdf.expanduser().resolve(),
        db_dir=args.db_dir.expanduser().resolve(),
        collection_name=args.collection,
        reset=not args.no_reset,
    )
    print(
        f"Ingestion complete: {stats['pages']} pages -> "
        f"{stats['chunks']} chunks stored in '{args.collection}' "
        f"({stats['collection_count']} total records) at {args.db_dir}."
    )


if __name__ == "__main__":
    main()
