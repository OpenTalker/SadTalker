"""Shared CLI and Gradio inference options."""
import torch


def select_device(cpu=False):
    if cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


def validate_pose_style(value, classes=46):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < classes or int(value) != value:
        raise ValueError(f"Pose style must be an integer from 0 to {classes - 1}.")
    return int(value)
