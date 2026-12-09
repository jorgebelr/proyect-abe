import os
import tempfile
import time
import unittest
from unittest.mock import patch

from src.scrapers import scheduled_sync


class DailySyncFreshnessTests(unittest.TestCase):
    def test_missing_dataset_requires_sync(self):
        with tempfile.TemporaryDirectory() as data_dir:
            with patch.object(scheduled_sync, "PROCESSED_DIR", data_dir):
                self.assertTrue(scheduled_sync.data_is_stale())

    def test_recent_datasets_do_not_require_sync(self):
        with tempfile.TemporaryDirectory() as data_dir:
            for filename in ("teams.csv", "matches.csv", "players.csv"):
                with open(os.path.join(data_dir, filename), "w", encoding="utf-8") as file:
                    file.write("data")
            with patch.object(scheduled_sync, "PROCESSED_DIR", data_dir):
                self.assertFalse(scheduled_sync.data_is_stale())

    def test_one_old_dataset_requires_sync(self):
        with tempfile.TemporaryDirectory() as data_dir:
            for filename in ("teams.csv", "matches.csv", "players.csv"):
                with open(os.path.join(data_dir, filename), "w", encoding="utf-8") as file:
                    file.write("data")
            old_timestamp = time.time() - 25 * 60 * 60
            os.utime(os.path.join(data_dir, "players.csv"), (old_timestamp, old_timestamp))
            with patch.object(scheduled_sync, "PROCESSED_DIR", data_dir):
                self.assertTrue(scheduled_sync.data_is_stale())


if __name__ == "__main__":
    unittest.main()
