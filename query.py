import argparse
from pathlib import Path

from config import INDEX_PATH
from rag import RAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Search or ask the indexed PDF.")
    parser.add_argument("question")
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--k", type=int, choices=range(1, 8), default=5)
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Enter a question or search phrase.")
    try:
        pipeline = RAG(args.index)
        if args.retrieve_only:
            sources = pipeline.retrieve(args.question, args.k)
        else:
            answer, sources = pipeline.answer(args.question, args.k)
            print(answer)
        for source in sources:
            print(f"\nPDF page {source['page']} (similarity {source['score']:.2f})")
            print(source["text"])
    except Exception as exc:
        parser.exit(1, f"Query failed: {exc}\n")


if __name__ == "__main__":
    main()
