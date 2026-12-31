import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from scipy.io import loadmat

from src.facerender.animate import chronological, write_batch
from src.generate_batch import parse_audio_length
from src.generate_facerender_batch import apply_camera_angles
from src.test_audio2coeff import Audio2Coeff
from src.utils.face_enhancer import iter_rgb


class StreamingTest(unittest.TestCase):
    def test_order_and_padding(self):
        for batch, count in ((1, 5), (2, 1), (3, 7), (4, 12)):
            ids = torch.arange(batch * ((count + batch - 1) // batch)).reshape(batch, -1)
            camera = chronological(ids)
            frames = chronological(ids[:, :, None, None, None].expand(-1, -1, 3, 2, 2))
            writer = Mock()
            written = 0
            for step in range(frames.size(1)):
                group = frames[:, step]
                self.assertTrue(torch.equal(camera[:, step], group[:, 0, 0, 0]))
                written += write_batch(writer, group / 255., count - written, None, 2)
            self.assertEqual([c.args[0][0, 0, 0] for c in writer.append_data.call_args_list],
                             list(range(count)))

    def test_nonfinite(self):
        with self.assertRaises(FloatingPointError):
            write_batch(Mock(), torch.full((1, 3, 2, 2), float('nan')), 1, None, 2)

    def test_camera(self):
        coeff = np.ones((3, 73))
        apply_camera_angles(coeff, [10], [-20, 20], [0])
        np.testing.assert_allclose(np.rad2deg(coeff[:, 64:67]), [[10, -20, 0], [10, 0, 0], [10, 20, 0]])
        self.assertTrue((coeff[:, :64] == 1).all() and (coeff[:, 67:] == 1).all())

    def test_short(self):
        with self.assertRaisesRegex(ValueError, 'one video frame'):
            parse_audio_length(639, 16000, 25)
        model = Audio2Coeff.__new__(Audio2Coeff)
        model.device = 'cpu'
        model.audio2pose_model = Mock()
        model.audio2pose_model.cfg.DATASET.NUM_CLASSES = 46
        model.audio2exp_model = Mock()
        with tempfile.TemporaryDirectory() as directory:
            for length in (1, 2, 3, 21):
                model.audio2pose_model.test.return_value = {'pose_pred': torch.ones(1, length, 6)}
                model.audio2exp_model.test.return_value = {'exp_coeff_pred': torch.ones(1, length, 64)}
                path = model.generate(dict(pic_name='p', audio_name='a'), directory, 0)
                np.testing.assert_allclose(loadmat(path)['coeff_3dmm'], np.ones((length, 70)))

    @patch('src.utils.face_enhancer.cv2.VideoCapture')
    def test_lazy_rgb(self, capture):
        stream = capture.return_value
        stream.read.return_value = True, np.array([[[1, 2, 3]]], dtype=np.uint8)
        frames = iter_rgb('example.mp4')
        self.assertEqual(next(frames).tolist(), [[[3, 2, 1]]])
        stream.read.assert_called_once()
        frames.close()
        stream.release.assert_called_once()

    def test_renderer_releases_batches(self):
        import weakref
        from src.facerender.modules import make_animation as renderer
        previous = []
        received = []

        def generate(*args, **kwargs):
            if previous:
                self.assertIsNone(previous[-1]())
            frame = torch.zeros(2, 3, 2, 2)
            previous.append(weakref.ref(frame))
            return {'prediction': frame}

        def emit(batch):
            received.append(batch.size(0))

        with patch.object(renderer, 'tqdm', lambda items, *_: items), \
                patch.object(renderer, 'keypoint_transformation', lambda *args: {}):
            result = renderer.make_animation(None, None, torch.zeros(2, 15000, 1), generate,
                                             lambda x: {}, None, lambda x: {}, emit=emit)
        self.assertIsNone(result)
        self.assertEqual(sum(received), 30000)
        self.assertIsNone(previous[-1]())
