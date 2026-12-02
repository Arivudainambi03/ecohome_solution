import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

import rag
import tools


class SyncVectorstoreTests(unittest.TestCase):
    def setUp(self):
        self.store = Chroma(client=chromadb.EphemeralClient(), collection_name=self.id().replace(".", "_")[-60:],
                            embedding_function=FakeEmbeddings(size=8))

    def test_rerun_is_idempotent_and_keeps_existing_ids(self):
        original = Document(page_content="Original", metadata={"source": "tips.txt"})
        added = Document(page_content="New", metadata={"source": "new.txt"})
        self.store.add_documents([original], ids=["legacy-id"])
        rag.sync_vectorstore(self.store, [original, added])
        self.assertEqual(rag.sync_vectorstore(self.store, [original, added]), 2)
        indexed = self.store.get()
        self.assertIn("legacy-id", indexed["ids"])
        self.assertEqual(set(indexed["documents"]), {"Original", "New"})

    def test_changed_and_removed_chunks_are_replaced(self):
        first = [Document(page_content=text, metadata={"source": "tips.txt"}) for text in ("A", "B")]
        rag.sync_vectorstore(self.store, first)
        total = rag.sync_vectorstore(self.store, [Document(page_content="A2", metadata={"source": "tips.txt"})])
        self.assertEqual(total, 1)
        self.assertEqual(self.store.get()["documents"], ["A2"])

    def test_deleted_source_files_are_removed(self):
        rag.sync_vectorstore(self.store, [Document(page_content="Old", metadata={"source": "old.txt"})])
        total = rag.sync_vectorstore(self.store, [Document(page_content="Kept", metadata={"source": "kept.txt"})])
        self.assertEqual(total, 1)
        self.assertEqual(self.store.get()["documents"], ["Kept"])

    def test_empty_splits_are_rejected(self):
        with self.assertRaises(ValueError):
            rag.sync_vectorstore(self.store, [])


class BuildVectorstoreTests(unittest.TestCase):
    def test_builds_persistent_index_from_directory(self):
        # Chroma may keep the SQLite file open on Windows until interpreter exit.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            docs = Path(temp) / "docs"
            docs.mkdir()
            (docs / "tip_a.txt").write_text("Charge EVs off-peak.", encoding="utf-8")
            (docs / "tip_b.txt").write_text("Seal air leaks.", encoding="utf-8")
            store, total = rag.build_vectorstore(docs, Path(temp) / "index", FakeEmbeddings(size=8))
            self.assertEqual(total, 2)
            self.assertEqual({Path(s["source"]).name for s in store.get()["metadatas"]}, {"tip_a.txt", "tip_b.txt"})

    def test_missing_documents_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, "No .txt documents"):
                rag.load_documents(temp)


class SearchToolTests(unittest.TestCase):
    def test_existing_index_is_opened_not_rebuilt(self):
        store = MagicMock()
        store.similarity_search.return_value = [Document(page_content="Tip", metadata={"source": "tips.txt"})]
        with patch.object(tools, "VECTORSTORE_DIR", MagicMock(**{"__truediv__.return_value.exists.return_value": True})), \
                patch.object(tools, "open_vectorstore", return_value=store), \
                patch.object(tools, "build_vectorstore") as build:
            result = tools.search_energy_tips.invoke({"query": "solar", "max_results": 2})
        build.assert_not_called()
        store.similarity_search.assert_called_once_with("solar", k=2)
        self.assertEqual(result["tips"][0]["source"], "tips.txt")

    def test_missing_index_is_built_and_errors_are_reported(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(tools, "VECTORSTORE_DIR", Path(temp)), \
                patch.object(tools, "build_vectorstore", side_effect=FileNotFoundError("No .txt documents")):
            result = tools.search_energy_tips.invoke({"query": "solar"})
        self.assertIn("No .txt documents", result["error"])


if __name__ == "__main__":
    unittest.main()
