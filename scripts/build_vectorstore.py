"""Build or refresh the local Chroma vector store from data/documents.

Embeddings are computed locally with the ONNX all-MiniLM-L6-v2 model bundled
with ChromaDB; no API key is needed. The model (~80 MB) is downloaded to the
user cache on first use, after which indexing works offline.

Usage:
    python scripts/build_vectorstore.py
    python scripts/build_vectorstore.py --query "EV charging tips"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import DOCUMENTS_DIR, VECTORSTORE_DIR, build_vectorstore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents-dir", default=str(DOCUMENTS_DIR))
    parser.add_argument("--persist-dir", default=str(VECTORSTORE_DIR))
    parser.add_argument("--query", help="Optional query to run against the index after building")
    parser.add_argument("-k", type=int, default=3, help="Results to show for --query (default: 3)")
    args = parser.parse_args()

    vectorstore, total = build_vectorstore(args.documents_dir, args.persist_dir)
    print(f"Indexed documents from {args.documents_dir}; {total} vectors stored in {args.persist_dir}")

    if args.query:
        for rank, doc in enumerate(vectorstore.similarity_search(args.query, k=args.k), start=1):
            preview = doc.page_content[:120].replace("\n", " ")
            print(f"{rank}. [{Path(doc.metadata.get('source', '?')).name}] {preview}...")


if __name__ == "__main__":
    main()
