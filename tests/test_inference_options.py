import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from src.generate_batch import generate_blink_seq_randomly
from src.utils.init_path import CheckpointError, init_path
from src.utils.runtime import select_device, validate_pose_style


class InferenceOptions(unittest.TestCase):
    def test_short_blinks(self):
        for frames in range(19, 24):
            blink = generate_blink_seq_randomly(frames)
            self.assertEqual(blink.shape, (frames, 1))
            self.assertEqual(blink.max(), 0 if frames < 22 else 1)

    def test_pose_style(self):
        for value in (0, 45, 45.0):
            self.assertEqual(validate_pose_style(value), value)
        for value in (-1, 46, 1.5, None, True):
            with self.assertRaises(ValueError):
                validate_pose_style(value)

    def test_device_selection(self):
        with patch("torch.cuda.is_available", return_value=False), \
             patch.object(torch.backends, "mps", create=True) as mps:
            mps.is_available.return_value = True
            self.assertEqual(select_device(), "mps")
            self.assertEqual(select_device(cpu=True), "cpu")
            mps.is_available.return_value = False
            self.assertEqual(select_device(), "cpu")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device(), "cuda")

    def test_reference_validation(self):
        from src.gradio_demo import SadTalker
        with self.assertRaisesRegex(ValueError, "Choose pose"):
            SadTalker().test(None, None, use_ref_video=True, ref_video=__file__, ref_info="bad")


class CheckpointSelection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="model path ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "SadTalker_V0.0.2_256.safetensors"
        self.mapping = self.root / "mapping_00229-model.pth.tar"

    def test_missing_or_wrong_size(self):
        with self.assertRaisesRegex(CheckpointError, "256.safetensors"):
            init_path(self.root, "config", 256)
        self.model.write_bytes(b"test")
        with self.assertRaisesRegex(CheckpointError, "512.safetensors"):
            init_path(self.root, "config", 512)

    def test_damage(self):
        self.mapping.write_bytes(b"test")
        self.model.write_bytes(b"broken")
        with self.assertRaisesRegex(CheckpointError, "Cannot read") as failure:
            init_path(self.root, "config", 256)
        self.assertIsNotNone(failure.exception.__cause__)
        save_file({"generator.weight": torch.zeros(1)}, str(self.model))
        with self.assertRaisesRegex(CheckpointError, "audio2pose"):
            init_path(self.root, "config", 256)

    def test_quoted_path_and_renderer_requirements(self):
        save_file({name + ".test": torch.zeros(1) for name in
                   ("audio2pose", "audio2exp", "face_3drecon", "generator", "kp_extractor")},
                  str(self.model))
        self.mapping.write_bytes(b"test")
        paths = init_path(f'"{self.root}"', "config", 256)
        self.assertEqual(paths["checkpoint"], str(self.model))
        with self.assertRaisesRegex(CheckpointError, "00109"):
            init_path(self.root, "config", 256, preprocess="full")
        with self.assertRaisesRegex(CheckpointError, "epoch_00190"):
            init_path(self.root, "config", 256, renderer="pirender")

    def test_legacy(self):
        for name in ("auido2pose_00140-model.pth", "auido2exp_00300-model.pth",
                     "facevid2vid_00189-model.pth.tar", "epoch_20.pth", self.mapping.name):
            (self.root / name).write_bytes(b"test")
        self.assertFalse(init_path(self.root, "config", 256)["use_safetensor"])
        self.model.write_bytes(b"broken")
        self.assertFalse(init_path(self.root, "config", 256, old_version=True)["use_safetensor"])
