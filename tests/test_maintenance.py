import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.utils.result_path import output_path, publish_video
from src.utils.text2speech import first_model, TTSTalker


class Maintenance(unittest.TestCase):
    def test_output_names(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("demo", "demo.mp4", "demo.MP4"):
                self.assertEqual(output_path(d, name), Path(d, "demo.mp4"))
            for name in ("", "..", ".mp4", "../file", "/tmp/out", r"C:\test", "a/b"):
                with self.assertRaises(ValueError):
                    output_path(d, name)
            self.assertRegex(output_path(d).name, r"^\d{4}_\d\d_\d\d_\d\d\.\d\d\.\d\d\.mp4$")

    def test_exclusive_publish(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d, "source")
            source.write_bytes(b"one")
            target = output_path(d, "clip")
            publish_video(source, target)
            source.write_bytes(b"two")
            with self.assertRaises(FileExistsError):
                output_path(d, "clip")
            with self.assertRaises(FileExistsError):
                publish_video(source, target)
            self.assertEqual(target.read_bytes(), b"one")

    def test_cleanup_isolated(self):
        import inference
        with tempfile.TemporaryDirectory() as d:
            saved = Path(d, "out")
            saved.mkdir()
            (saved / "keep").touch()
            args = SimpleNamespace(result_dir=d, result_name="out", verbose=False)
            with patch.object(inference, "render", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    inference.main(args)
            self.assertTrue((saved / "keep").exists())
            self.assertEqual(list(Path(d).iterdir()), [saved])

    def test_list_and_manager(self):
        for value in (["model"], SimpleNamespace(list_models=lambda: ["model"]),
                      SimpleNamespace(list_tts_models=lambda: ["model"])):
            self.assertEqual(first_model(SimpleNamespace(list_models=lambda: value)), "model")
        self.assertEqual(first_model(SimpleNamespace(models=["model"])), "model")
        with self.assertRaises(ValueError):
            first_model(SimpleNamespace(models=[]))

    def test_voice_options(self):
        t = TTSTalker()
        t.tts = Mock(is_multi_speaker=True, is_multi_lingual=True, speakers=["first"])
        for reference, opts in [(None, {"speaker": "first"}), ("ref.wav", {"speaker_wav": "ref.wav"})]:
            path = t.test("test", reference_audio=reference)
            self.addCleanup(Path(path).unlink)
            t.tts.tts_to_file.assert_called_with("test", file_path=path, language="en", **opts)
        t.tts.is_multi_speaker = t.tts.is_multi_lingual = False
        path = t.test("test")
        self.addCleanup(Path(path).unlink)
        t.tts.tts_to_file.assert_called_with("test", file_path=path)
        with self.assertRaises(ValueError):
            t.test("test", reference_audio="ref.wav")

    def test_optional_tts_ui(self):
        import app_sadtalker
        with patch.object(app_sadtalker, "find_spec", return_value=object()), \
             patch.object(app_sadtalker, "in_webui", False):
            self.assertTrue(app_sadtalker.sadtalker_demo().blocks)

    def test_basicsr(self):
        from basicsr.data.degradations import rgb_to_grayscale
        self.assertTrue(callable(rgb_to_grayscale))
        script = Path("scripts/setup-py311.sh").read_text()
        pins = [line.split("=")[1] for line in script.splitlines()
                if line.startswith(("revision=", "digest="))]
        self.assertEqual(len(pins), 2)
        for path in ("requirements.txt", "req.txt", "requirements3d.txt"):
            self.assertIn(".zip#sha256=".join(pins), Path(path).read_text())
