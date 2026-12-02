import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_document  # noqa: E402
import create_database  # noqa: E402
from models.energy import DatabaseManager, EnergyUsage, SolarGeneration  # noqa: E402


class CreateDatabaseScriptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db_path = str(Path(temp.name) / "nested" / "energy.db")

    def count(self):
        db = DatabaseManager(self.db_path)
        try:
            with db.get_session() as session:
                return session.query(EnergyUsage).count(), session.query(SolarGeneration).count()
        finally:
            db.engine.dispose()

    def test_creates_expected_record_counts(self):
        self.assertEqual(create_database.create_database(self.db_path, days=2, seed=1), (144, 26))
        self.assertEqual(self.count(), (144, 26))

    def test_reset_replaces_instead_of_appending(self):
        create_database.create_database(self.db_path, days=1, seed=1)
        create_database.create_database(self.db_path, days=1, seed=1)
        self.assertEqual(self.count(), (144, 26))
        create_database.create_database(self.db_path, days=1, seed=1, reset=True)
        self.assertEqual(self.count(), (72, 13))

    def test_rejects_non_positive_days(self):
        with self.assertRaises(ValueError):
            create_database.create_database(self.db_path, days=0)


class AddDocumentScriptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_writes_document_with_citation(self):
        path = add_document.write_document("Pool Pump: Scheduling!", "- Run off-peak.", self.dir,
                                           source="Example Org", url="https://example.org/pool")
        self.assertEqual(path.name, "tip_pool_pump_scheduling.txt")
        self.assertEqual(path.read_text(encoding="utf-8"),
                         "Pool Pump: Scheduling!\n\n- Run off-peak.\n\nSource: Example Org\nhttps://example.org/pool\n")

    def test_refuses_to_overwrite_unless_requested(self):
        add_document.write_document("Lighting", "Use LEDs.", self.dir)
        with self.assertRaises(FileExistsError):
            add_document.write_document("Lighting", "Other", self.dir)
        path = add_document.write_document("Lighting", "Other", self.dir, overwrite=True)
        self.assertEqual(path.read_text(encoding="utf-8"), "Lighting\n\nOther\n")

    def test_rejects_empty_input(self):
        for title, body in (("", "text"), ("Title", "  "), ("!!!", "text")):
            with self.subTest(title=title, body=body), self.assertRaises(ValueError):
                add_document.write_document(title, body, self.dir)


if __name__ == "__main__":
    unittest.main()
