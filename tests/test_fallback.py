import unittest
from unittest.mock import Mock
import numpy as np

from src.utils.croper import Preprocesser


class TestMissingFace(unittest.TestCase):
    def setUp(self):
        self.cropper = Preprocesser.__new__(Preprocesser)
        self.cropper.predictor = Mock()
        self.frame = np.zeros((48, 72, 3), dtype=np.uint8)

    def test_full_frame_opt_in(self):
        for boxes in (None, [], np.empty((0, 5)), [[2, 3, 2, 4]]):
            self.cropper.predictor.det_net.detect_faces.return_value = boxes
            with self.assertLogs("src.utils.croper", level="WARNING"):
                frames, crop, quad = self.cropper.crop([self.frame], allow_full_frame=True)
            self.assertIs(frames[0], self.frame)
            self.assertEqual(crop, (0, 0, 72, 48))
            self.assertEqual(quad, crop)
        self.cropper.predictor.detector.get_landmarks.assert_not_called()

    def test_crop_is_strict_even_when_not_still(self):
        self.cropper.predictor.det_net.detect_faces.return_value = [[1, 1, 20, 20]]
        for points in (None, []):
            self.cropper.predictor.detector.get_landmarks.return_value = points
            for still in (True, False):
                with self.assertRaisesRegex(RuntimeError, "No facial landmarks"):
                    self.cropper.crop([self.frame], still=still)

    def test_model_failure_is_not_a_missed_detection(self):
        self.cropper.predictor.det_net.detect_faces.side_effect = RuntimeError("device error")
        with self.assertRaisesRegex(RuntimeError, "device error"):
            self.cropper.crop([self.frame], allow_full_frame=True)
