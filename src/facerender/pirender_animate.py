"""PIRender for SadTalker, adapted from PR #458 and RenYurui/PIRender."""
import torch
import yaml
from tqdm import tqdm

from src.facerender.animate import AnimateFromCoeff
from src.facerender.pirender.face_model import FaceGenerator, convert_flow_to_deformation, warp_image


class PIRender(AnimateFromCoeff):
    def __init__(self, paths, device):
        self.device = device
        with open(paths['pirender_yaml_path']) as f:
            params = yaml.safe_load(f)['gen']['param']
        self.net = FaceGenerator(**params)
        state = torch.load(paths['pirender_checkpoint'], map_location='cpu', weights_only=True)
        self.net.load_state_dict(state['net_G_ema'], strict=True)
        self.net.to(device).eval()

    @torch.no_grad()
    def predict(self, x, source_image, source_semantics, target_semantics, emit=None):
        # The trained mapping network consumes crop parameters in 256 coordinates.
        ratio = source_image.shape[-1] / 256.0
        semantics = target_semantics.clone()
        semantics[:, :, 70] *= ratio
        semantics[:, :, 71:73] /= ratio
        image = source_image * 2 - 1
        # Estimate motion at the checkpoint's training resolution. Warp and
        # refine the original high-resolution image, not an upscaled result.
        low = None
        if image.shape[-1] != 256:
            low = torch.nn.functional.interpolate(image, (256, 256), mode='area')
        frames = []
        for i in tqdm(range(semantics.shape[1]), "PIRender"):
            if low is None:
                frame = self.net(image, semantics[:, i])['fake_image']
            else:
                desc = self.net.mapping_net(semantics[:, i])
                flow = self.net.warpping_net(low, desc)['flow_field']
                warped = warp_image(image, convert_flow_to_deformation(flow))
                frame = self.net.editing_net(image, warped, desc)
            if emit is None:
                frames.append(frame)
            else:
                emit((frame + 1) / 2)
            del frame
        if emit is not None:
            return
        return (torch.stack(frames, dim=1) + 1) / 2
