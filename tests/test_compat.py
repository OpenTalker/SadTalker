"""Run from the repository root with python -m unittest discover -s tests."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image


class Regression(unittest.TestCase):
    def test_alignment(self):
        from src.face3d.util.preprocess import align_img
        points = np.array([[-1, 1, 0], [1, 1, 0], [0, 0, 1],
                           [-1, -1, 0], [1, -1, 0]], dtype=float)
        params, image, lm, _ = align_img(Image.new("RGB", (256, 256)),
                                         points[:, :2]*102 + 128, points)
        np.testing.assert_allclose(params, [256, 256, 1, 128, 128], atol=1e-6)
        self.assertEqual(image.size, (224, 224))
        self.assertEqual(lm.shape, (5, 2))

    def test_mel(self):
        from src.utils import audio
        mel = audio.melspectrogram(np.zeros(16000, dtype=np.float32))
        self.assertEqual(mel.shape[0], 80)
        self.assertTrue(np.isfinite(mel).all())

    def test_cli(self):
        subprocess.run([sys.executable, 'inference.py', '--help'],
                       stdout=subprocess.DEVNULL, check=True, timeout=180)

    def test_camera(self):
        from src.generate_facerender_batch import gen_camera_pose
        for angles, frames, expected in [
            ([0, 10], 1, [0, 0]), ([3, 3], 3, [3]*4),
            ([0, 0, 10], 3, [0, 5, 10, 10]),
            ([0, 10, 0], 5, [0, 5, 10, 5, 0, 0])]:
            result = gen_camera_pose(angles, frames, 2)
            np.testing.assert_allclose(result, np.reshape(expected, (2, -1)))

    def test_landmark(self):
        from src.face3d.util.my_awing_arch import calculate_points
        heat = np.zeros((1, 1, 64, 64))
        heat[0, 0, 23, 30] = 1
        np.testing.assert_allclose(calculate_points(heat), [[[30.5, 23.5]]])

    def test_mux(self):
        from src.utils.videoio import save_video_with_watermark
        with tempfile.TemporaryDirectory() as d:
            video = os.path.join(d, 'short clip.mp4')
            audio = os.path.join(d, 'short audio.wav')
            for source, target in [(next(Path('examples/ref_video').glob('*.mp4')), video),
                                   (Path('examples/driven_audio/chinese_news.wav'), audio)]:
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(source),
                                '-t', '0.3', '-an' if target == video else '-vn',
                                target], check=True)
            for flag in (True, False):
                output = os.path.join(d, f'out {flag}.mp4')
                save_video_with_watermark(video, audio, output, flag)
                streams = subprocess.check_output(['ffprobe', '-v', 'error',
                    '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', output])
                self.assertIn(b'video', streams)
                self.assertIn(b'audio', streams)

    def test_mux_cleanup(self):
        from src.utils.videoio import save_video_with_watermark
        def simulate(args, **kwargs):
            if '-filter_complex' in args:
                raise subprocess.CalledProcessError(1, 'ffmpeg')
            Path(args[-1]).touch()

        with tempfile.TemporaryDirectory() as d, patch('subprocess.run', side_effect=simulate) as call:
            previous = os.getcwd()
            try:
                os.chdir(d)
                with self.assertRaises(subprocess.CalledProcessError):
                    save_video_with_watermark('v', 'a', 'out', True)
                args = call.call_args_list[0].args[0]
                self.assertIsInstance(args, list)
                self.assertFalse(Path(args[-1]).exists())
            finally:
                os.chdir(previous)

    def test_missing_face(self):
        from src.face3d.extract_kp_videos_safe import KeypointExtractor
        model = KeypointExtractor.__new__(KeypointExtractor)
        model.det_net = Mock()
        model.detector = Mock()
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        model.det_net.detect_faces.return_value = []
        np.testing.assert_equal(model.extract_keypoint(frame), -np.ones((68, 2)))
        model.detector.get_landmarks.assert_not_called()
        model.det_net.detect_faces.side_effect = RuntimeError('backend')
        with self.assertRaises(RuntimeError):
            model.extract_keypoint(frame)

    def test_ui(self):
        os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
        from app_sadtalker import sadtalker_demo
        app = sadtalker_demo()
        self.assertTrue(app.blocks)

    def test_expression_forward(self):
        import torch
        from src.audio2exp_models.networks import SimpleWrapperV2
        with torch.inference_mode():
            out = SimpleWrapperV2().eval()(torch.zeros(2, 1, 80, 16),
                                            torch.zeros(1, 2, 64), torch.zeros(1, 2))
        self.assertEqual(tuple(out.shape), (1, 2, 64))
        self.assertTrue(torch.isfinite(out).all())

    def test_detector_api(self):
        import face_alignment
        from src.face3d.extract_kp_videos import KeypointExtractor
        with patch.object(face_alignment, 'FaceAlignment') as ctor:
            KeypointExtractor('cpu')
            self.assertIn(ctor.call_args.args[0], face_alignment.LandmarksType)

    def test_quickstart(self):
        import quickstart
        self.assertTrue(quickstart.build().blocks)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'model.bin'
            assets = [(str(dest), 4, 'https://example.invalid/model.bin')]
            import hashlib
            hashes = {str(dest): hashlib.sha256(b'1234').hexdigest()}
            with patch.object(quickstart, 'ASSETS', assets), patch.dict(quickstart.SHA256, hashes):
                self.assertEqual(len(quickstart.missing()), 1)
                dest.write_bytes(b'1234')
                self.assertEqual(quickstart.missing(), [])
                dest.write_bytes(b'123')
                with self.assertRaises(quickstart.gr.Error):
                    quickstart.missing()
