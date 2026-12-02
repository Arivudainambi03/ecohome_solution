"""Knowledge-base loading and Chroma vector store helpers."""
from hashlib import sha256
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from local_embeddings import LocalEmbeddings

DOCUMENTS_DIR = Path("data/documents")
VECTORSTORE_DIR = Path("data/vectorstore")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_documents(documents_dir: Path | str = DOCUMENTS_DIR) -> list[Document]:
    """Load every UTF-8 ``.txt`` file in ``documents_dir``."""
    paths = sorted(Path(documents_dir).glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No .txt documents found in {Path(documents_dir).as_posix()}")
    documents = []
    for path in paths:
        documents.extend(TextLoader(path.as_posix(), encoding="utf-8").load())
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def open_vectorstore(
    persist_directory: Path | str = VECTORSTORE_DIR,
    embeddings: Embeddings | None = None,
) -> Chroma:
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings or LocalEmbeddings(),
    )


def sync_vectorstore(vectorstore: Chroma, splits: list[Document]) -> int:
    """Make the store mirror ``splits``.

    Unchanged chunks keep their existing IDs, so rerunning is idempotent.
    Chunks from sources no longer present in ``splits`` are deleted.
    Returns the total number of vectors in the store.
    """
    if not splits:
        raise ValueError("The documents contain no indexable text")
    chunks_by_source: dict[str, list[Document]] = {}
    for chunk in splits:
        chunks_by_source.setdefault(chunk.metadata["source"], []).append(chunk)

    indexed = vectorstore.get(include=["metadatas"])
    stale = [
        chunk_id for chunk_id, metadata in zip(indexed["ids"], indexed["metadatas"])
        if (metadata or {}).get("source") not in chunks_by_source
    ]
    if stale:
        vectorstore.delete(ids=stale)

    for source, chunks in chunks_by_source.items():
        existing = vectorstore.get(where={"source": source}, include=["documents"])
        unmatched = dict(zip(existing["ids"], existing["documents"]))
        ids = []
        for chunk in chunks:
            chunk_id = next((key for key, text in unmatched.items() if text == chunk.page_content), None)
            ids.append(chunk_id)
            if chunk_id is not None:
                del unmatched[chunk_id]
        for index, chunk_id in enumerate(ids):
            if chunk_id is None:
                if unmatched:
                    chunk_id = next(iter(unmatched))
                    del unmatched[chunk_id]
                else:
                    chunk_id = sha256(f"{source}\0{index}\0{chunks[index].page_content}".encode("utf-8")).hexdigest()
                ids[index] = chunk_id
        vectorstore.add_documents(chunks, ids=ids)
        if unmatched:
            vectorstore.delete(ids=list(unmatched))
    return len(vectorstore.get()["ids"])


def build_vectorstore(
    documents_dir: Path | str = DOCUMENTS_DIR,
    persist_directory: Path | str = VECTORSTORE_DIR,
    embeddings: Embeddings | None = None,
) -> tuple[Chroma, int]:
    """Load, split and index the knowledge base. Returns the store and vector count."""
    splits = split_documents(load_documents(documents_dir))
    vectorstore = open_vectorstore(persist_directory, embeddings)
    return vectorstore, sync_vectorstore(vectorstore, splits)
