import unittest
from unittest.mock import patch

import numpy as np

from local_embeddings import LocalEmbeddings


class LocalEmbeddingTests(unittest.TestCase):
    def test_document_and_query_vectors(self):
        with patch("local_embeddings.ONNXMiniLM_L6_V2") as model:
            model.return_value.return_value = [np.array([0.25, 0.75])]
            embeddings = LocalEmbeddings()
            self.assertEqual(embeddings.embed_documents(["solar"]), [[0.25, 0.75]])
            self.assertEqual(embeddings.embed_query("solar"), [0.25, 0.75])
            self.assertEqual(embeddings.embed_documents([]), [])
            self.assertEqual(model.return_value.call_count, 2)


if __name__ == "__main__":
    unittest.main()
