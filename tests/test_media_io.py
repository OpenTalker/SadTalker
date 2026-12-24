import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from src.face3d.extract_kp_videos_safe import KeypointExtractor
from src.utils.preprocess import CropAndExtract
from src.utils.videoio import prepare_audio


class MediaIO(unittest.TestCase):
    def test_degenerate_reference_box(self):
        detector = KeypointExtractor.__new__(KeypointExtractor)
        detector.det_net, detector.detector = Mock(), Mock()
        detector.det_net.detect_faces.return_value = [[33, 4, 40, 10]]
        landmarks = detector.extract_keypoint(np.zeros((32, 32, 3), dtype=np.uint8))
        np.testing.assert_array_equal(landmarks, -np.ones((68, 2)))
        detector.detector.get_landmarks.assert_not_called()

    def test_unreadable_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "broken.mp4"
            file.touch()
            with self.assertRaisesRegex(ValueError, "No readable frames"):
                CropAndExtract.__new__(CropAndExtract).generate(str(file), directory)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_audio_formats_and_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "speech #1.wav"
            for codec in ("pcm_f64le", "pcm_f32le", "pcm_s24le", "pcm_s16le"):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i",
                                "examples/driven_audio/bus_chinese.wav", "-t", "0.4",
                                "-ar", "44100", "-ac", "2", "-c:a", codec, str(source)], check=True)
                before = source.read_bytes()
                dest = prepare_audio(source, directory)
                self.assertEqual(source.read_bytes(), before)
                with wave.open(dest, "rb") as audio:
                    if codec == "pcm_s16le":
                        self.assertEqual(Path(dest), source.resolve())
                        self.assertEqual(audio.getparams()[:3], (2, 2, 44100))
                    else:
                        self.assertEqual(audio.getparams()[:4], (1, 2, 16000, 6400))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_bad_audio_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.wav"
            source.touch()
            with self.assertRaisesRegex(ValueError, "decode audio"):
                prepare_audio(source, directory)
            with wave.open(str(source), "wb") as audio:
                audio.setparams((1, 2, 16000, 100, "NONE", ""))
                audio.writeframes(bytes(200))
            with self.assertRaisesRegex(ValueError, "40 ms"):
                prepare_audio(source, directory)
            self.assertEqual(list(Path(directory).iterdir()), [source])
