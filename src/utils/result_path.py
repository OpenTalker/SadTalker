"""Keep user-selected output names separate from disposable work directories."""
import os
import shutil
from pathlib import Path, PureWindowsPath
from time import strftime


def output_path(directory, name=None):
    if name is None:
        name = strftime("%Y_%m_%d_%H.%M.%S")
    if name.lower().endswith(".mp4"):
        name = name[:-4]
    if (not name.strip(" .") or any(c in name for c in '/\\:\0')
            or PureWindowsPath(name + ".mp4").is_reserved()):
        raise ValueError("--result_name must be a plain filename, e.g. demo.mp4")
    target = Path(directory) / (name + ".mp4")
    if os.path.lexists(target):
        raise FileExistsError(f"Output already exists: {target}")
    return target


def publish_video(source, target):
    # Exclusive creation also protects against another job finishing first.
    with open(source, "rb") as video, target.open("xb") as output:
        try:
            shutil.copyfileobj(video, output)
            output.flush()
        except BaseException:
            output.close()
            target.unlink()
            raise
