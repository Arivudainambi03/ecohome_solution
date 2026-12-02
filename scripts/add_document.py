"""Add a new energy-tip document to the knowledge base and re-index it.

The document is written to data/documents/tip_<slug>.txt using the same layout
as the existing tips (title, body, optional source citation).

Usage:
    python scripts/add_document.py --title "Pool Pump Scheduling" --body-file notes.txt
    python scripts/add_document.py --title "Lighting" --body "- Use LED bulbs." \
        --source "U.S. Department of Energy, Lighting Choices" --url https://www.energy.gov/...
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import DOCUMENTS_DIR, VECTORSTORE_DIR, build_vectorstore  # noqa: E402


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    if not slug:
        raise ValueError("title must contain letters or digits")
    return slug


def write_document(
    title: str,
    body: str,
    documents_dir: Path | str = DOCUMENTS_DIR,
    source: str | None = None,
    url: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a tip document and return its path."""
    title, body = title.strip(), body.strip()
    if not title or not body:
        raise ValueError("title and body must not be empty")
    path = Path(documents_dir) / f"tip_{slugify(title)}.txt"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path.as_posix()} already exists; use --overwrite to replace it")
    parts = [title, body]
    citation = "\n".join(line for line in (f"Source: {source}" if source else None, url) if line)
    if citation:
        parts.append(citation)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--title", required=True, help="Document title, also used for the file name")
    body = parser.add_mutually_exclusive_group(required=True)
    body.add_argument("--body", help="Document text")
    body.add_argument("--body-file", type=Path, help="UTF-8 text file containing the document body")
    parser.add_argument("--source", help="Citation name, e.g. the publishing organisation and page title")
    parser.add_argument("--url", help="Citation URL")
    parser.add_argument("--documents-dir", default=str(DOCUMENTS_DIR))
    parser.add_argument("--persist-dir", default=str(VECTORSTORE_DIR))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing document with the same title")
    parser.add_argument("--no-index", action="store_true", help="Only write the file; skip re-indexing")
    args = parser.parse_args()

    text = args.body if args.body is not None else args.body_file.read_text(encoding="utf-8")
    path = write_document(args.title, text, args.documents_dir, args.source, args.url, args.overwrite)
    print(f"Wrote {path.as_posix()}")
    if not args.no_index:
        _, total = build_vectorstore(args.documents_dir, args.persist_dir)
        print(f"Re-indexed knowledge base; {total} vectors stored in {args.persist_dir}")


if __name__ == "__main__":
    main()
