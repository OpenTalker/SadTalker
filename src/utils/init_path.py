import os
from pathlib import Path

from safetensors import safe_open


class CheckpointError(RuntimeError):
    """A model selection error suitable for display in the UI."""


def normalize_checkpoint_dir(directory):
    path = os.fspath(directory).strip()
    if len(path) >= 2 and path[0] == path[-1] and path[0] in ("'", '"'):
        path = path[1:-1]
    if not path:
        raise ValueError("Set a non-empty checkpoint directory.")
    return os.path.expanduser(path)


def validate_checkpoints(paths, renderer):
    keys = ["checkpoint"] if paths["use_safetensor"] else [
        "audio2pose_checkpoint", "audio2exp_checkpoint", "path_of_net_recon_model"]
    if renderer == "pirender":
        keys.append("pirender_checkpoint")
    else:
        keys.append("mappingnet_checkpoint")
        if not paths["use_safetensor"]:
            keys.append("free_view_checkpoint")
    missing = [paths[k] for k in keys if not os.path.isfile(paths[k]) or not os.path.getsize(paths[k])]
    if missing:
        raise CheckpointError(
            "Missing or empty model files: " + ", ".join(os.path.basename(name) for name in missing) +
            ". Check the selected size and checkpoint directory. Download the corresponding "
            "weights from https://github.com/OpenTalker/SadTalker#2-download-models "
            "(PIRender requires an additional checkpoint).")
    if paths["use_safetensor"]:
        path = paths["checkpoint"]
        try:
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                groups = {key.split(".", 1)[0] for key in checkpoint.keys()}
        except Exception as exc:
            raise CheckpointError(f"Cannot read {os.path.basename(path)}. Check the file and download it again if damaged.") from exc
        required = {"audio2pose", "audio2exp", "face_3drecon"}
        if renderer == "facevid2vid":
            required.update(("generator", "kp_extractor"))
        if required - groups:
            raise CheckpointError(f"Incomplete SadTalker checkpoint {os.path.basename(path)}. Missing: {sorted(required - groups)}")


def init_path(checkpoint_dir, config_dir, size=512, old_version=False, preprocess='crop',
              renderer='facevid2vid'):
    checkpoint_dir = normalize_checkpoint_dir(checkpoint_dir)
    directory = Path(checkpoint_dir)
    selected = directory / f"SadTalker_V0.0.2_{size}.safetensors"
    legacy = directory / "auido2pose_00140-model.pth"
    if old_version or (legacy.is_file() and not any(directory.glob("SadTalker_V0.0.2_*.safetensors"))):
        sadtalker_paths = {
            'wav2lip_checkpoint': str(directory / 'wav2lip.pth'),
            'audio2pose_checkpoint': str(legacy),
            'audio2exp_checkpoint': str(directory / 'auido2exp_00300-model.pth'),
            'free_view_checkpoint': str(directory / 'facevid2vid_00189-model.pth.tar'),
            'path_of_net_recon_model': str(directory / 'epoch_20.pth'),
        }
        use_safetensor = False
    else:
        sadtalker_paths = {"checkpoint": str(selected)}
        use_safetensor = True

    sadtalker_paths['dir_of_BFM_fitting'] = os.path.join(config_dir) # , 'BFM_Fitting'
    sadtalker_paths['audio2pose_yaml_path'] = os.path.join(config_dir, 'auido2pose.yaml')
    sadtalker_paths['audio2exp_yaml_path'] = os.path.join(config_dir, 'auido2exp.yaml')
    sadtalker_paths['use_safetensor'] =  use_safetensor # os.path.join(config_dir, 'auido2exp.yaml')

    if 'full' in preprocess:
        sadtalker_paths['mappingnet_checkpoint'] = os.path.join(checkpoint_dir, 'mapping_00109-model.pth.tar')
        sadtalker_paths['facerender_yaml'] = os.path.join(config_dir, 'facerender_still.yaml')
    else:
        sadtalker_paths['mappingnet_checkpoint'] = os.path.join(checkpoint_dir, 'mapping_00229-model.pth.tar')
        sadtalker_paths['facerender_yaml'] = os.path.join(config_dir, 'facerender.yaml')

    sadtalker_paths['pirender_checkpoint'] = os.path.join(checkpoint_dir, 'epoch_00190_iteration_000400000_checkpoint.pt')
    sadtalker_paths['pirender_yaml_path'] = os.path.join(config_dir, 'facerender_pirender.yaml')
    validate_checkpoints(sadtalker_paths, renderer)
    return sadtalker_paths
