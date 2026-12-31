import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import quickstart


class AssetIntegrity(unittest.TestCase):
    def test_manifest(self):
        for name, _, _ in quickstart.ASSETS:
            self.assertRegex(quickstart.SHA256[name], r"^[0-9a-f]{64}$")

    def test_wrong_bytes_with_correct_size(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "model.bin"
            assets = [(dest.as_posix(), 4, "https://example.invalid/model.bin")]
            hashes = {dest.as_posix(): hashlib.sha256(b"good").hexdigest()}
            with patch.object(quickstart, "ASSETS", assets), patch.object(quickstart, "SHA256", hashes):
                dest.write_bytes(b"good")
                self.assertEqual(quickstart.missing(), [])
                dest.write_bytes(b"oops")
                with self.assertRaisesRegex(quickstart.gr.Error, "SHA-256"):
                    quickstart.missing()
                self.assertEqual(dest.read_bytes(), b"oops")
                dest.unlink()
                def download(command, **kwargs):
                    Path(command[command.index("-o") + 1]).write_bytes(b"oops")
                with patch.object(quickstart.subprocess, "run", side_effect=download):
                    with self.assertRaisesRegex(quickstart.gr.Error, "SHA-256"):
                        quickstart.prepare(lambda *args, **kwargs: None)
                self.assertFalse(dest.exists())
