import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import EMBEDDING_MODEL, INDEX_PATH, PDF_PATH
from rag import make_embeddings


def extract_chunks(pdf_path: Path, max_pages: int | None) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=130)
    chunks = []
    empty_pages = 0
    with pdf_path.open("rb") as pdf_file:
        reader = PdfReader(pdf_file)
        count = len(reader.pages)
        if max_pages is not None:
            count = min(count, max_pages)

        for offset in range(count):
            page = reader.pages[offset]
            try:
                content = (page.extract_text(extraction_mode="layout") or "").strip()
            except Exception as exc:
                raise ValueError(f"Text extraction failed on PDF page {offset + 1}.") from exc
            if content:
                chunks.extend(
                    {"page": offset + 1, "text": text}
                    for text in splitter.split_text(content)
                )
            else:
                empty_pages += 1
            if (offset + 1) % 50 == 0 or offset + 1 == count:
                print(f"Read {offset + 1}/{count} PDF pages", flush=True)

    print(f"Extracted {len(chunks)} chunks. Pages without readable text: {empty_pages}.")
    if not chunks:
        raise ValueError("No text extracted. Use a searchable PDF or run OCR first.")
    return chunks


def build_index(pdf_path: Path, output: Path, max_pages: int | None = None) -> None:
    chunks = extract_chunks(pdf_path, max_pages)
    embeddings = make_embeddings(EMBEDDING_MODEL)
    index = None
    batch_size = 128
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = np.asarray(
            embeddings.embed_documents([chunk["text"] for chunk in batch]),
            dtype=np.float32,
        )
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        print(f"Indexed {index.ntotal}/{len(chunks)} chunks", flush=True)

    metadata = {
        "version": 1,
        "filename": pdf_path.name,
        "embedding_model": EMBEDDING_MODEL,
        "max_pages": max_pages,
        "chunks": chunks,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False))
            archive.writestr("index.faiss", faiss.serialize_index(index).tobytes())
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Index ready: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the local PDF search index.")
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    parser.add_argument("--output", type=Path, default=INDEX_PATH)
    parser.add_argument("--max-pages", type=int, help="Index the first N PDF pages.")
    args = parser.parse_args()
    if args.max_pages is not None and args.max_pages < 1:
        parser.error("--max-pages must be at least 1.")
    if args.pdf.resolve() == args.output.resolve():
        parser.error("The index output must differ from the input PDF.")
    try:
        build_index(args.pdf, args.output, args.max_pages)
    except Exception as exc:
        parser.exit(1, f"Indexing failed: {exc}\n")


if __name__ == "__main__":
    main()
