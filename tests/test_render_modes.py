"""Focused checks for #458, #704 and #1044. No model download required."""
import unittest
import torch
from torch.nn import functional as F
from src.facerender.modules.util import make_coordinate_grid
from src.facerender.modules.dense_motion import DenseMotionNetwork
from src.facerender.pirender.base_function import LayerNorm2d


class RendererTests(unittest.TestCase):
    def devices(self):
        yield "cpu"
        if torch.backends.mps.is_available():
            yield "mps"

    def test_affine(self):
        torch.manual_seed(761)
        layer = LayerNorm2d(8)
        with torch.no_grad():
            layer.weight.normal_()
            layer.bias.normal_()
            for size in (32, 256, 512):
                x = torch.randn(2, 8, size, size)
                shape = x.shape[1:]
                expected = F.layer_norm(x, shape,
                    layer.weight.cpu().expand(shape).contiguous(),
                    layer.bias.cpu().expand(shape).contiguous())
                for device in self.devices():
                    actual = layer.to(device)(x.to(device)).cpu()
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_grid(self):
        for device in self.devices():
            for dtype in (torch.float16, torch.float32):
                x = torch.zeros(1, device=device, dtype=dtype)
                grid = make_coordinate_grid((4, 8, 8), x)
                self.assertEqual(grid.device, x.device)
                self.assertEqual(grid.dtype, dtype)
                self.assertEqual(tuple(grid.shape), (4, 8, 8, 3))
                self.assertEqual(grid[-1, -1, -1].tolist(), [1., 1., 1.])

    def test_dense_motion(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS test")
        import os
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
            self.skipTest("Run with PYTORCH_ENABLE_MPS_FALLBACK=1")
        torch.manual_seed(761)
        model = DenseMotionNetwork(4, 1, 16, 1, 2, 4, 2).eval().to("mps")
        x = torch.randn(1, 2, 4, 8, 8).to("mps")
        kp = {"value": torch.rand(1, 1, 3).to("mps")}
        with torch.no_grad():
            full = model(x, kp, kp)["mask"]
            smaller = {"value": kp["value"].half()}
            mixed = model.half()(x.half(), smaller, smaller)["mask"]
            self.assertTrue(torch.isfinite(mixed).all().item())
            torch.testing.assert_close(mixed.float(), full, rtol=.01, atol=.003)
