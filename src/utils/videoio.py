import shutil
import wave
from pathlib import Path
import subprocess
import tempfile

import os

import cv2

def prepare_audio(source, work_dir):
    """Keep ordinary PCM WAVs intact and normalize other inputs before inference."""
    source = Path(source).resolve()
    if source.suffix.lower() == ".wav":
        try:
            with wave.open(str(source), "rb") as audio:
                if audio.getsampwidth() == 2 and audio.getnchannels() in (1, 2):
                    if audio.getnframes() * 25 < audio.getframerate():
                        raise ValueError("Audio must contain at least one video frame (40 ms).")
                    return str(source)
        except (wave.Error, EOFError):
            # Float WAV and other formats unsupported by wave go through FFmpeg.
            pass
    folder = Path(tempfile.mkdtemp(prefix="audio-", dir=work_dir))
    dest = folder / (source.stem + ".wav")
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
             "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)],
            check=True, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
        with wave.open(str(dest), "rb") as audio:
            if audio.getnframes() < 640:
                raise ValueError("Audio must contain at least one video frame (40 ms).")
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise ValueError("Cannot decode audio. Choose a file with a readable audio track.") from exc
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return str(dest)


def load_video_to_cv2(input_path):
    video_stream = cv2.VideoCapture(input_path)
    fps = video_stream.get(cv2.CAP_PROP_FPS)
    full_frames = [] 
    while 1:
        still_reading, frame = video_stream.read()
        if not still_reading:
            video_stream.release()
            break 
        full_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return full_frames

def save_video_with_watermark(video, audio, save_path, watermark=False):
    with tempfile.TemporaryDirectory() as tmp:
        temp_file = os.path.join(tmp, 'mux.mp4')
        # Use argument list (no shell) to avoid OS command injection via file paths
        # that may contain shell metacharacters (CWE-78).
        subprocess.run(
            ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
             '-i', video, '-i', audio, '-vcodec', 'copy', temp_file],
            check=True,
        )

        if watermark is False:
            shutil.move(temp_file, save_path)
        else:
            # watermark
            try:
                ##### check if stable-diffusion-webui
                import webui
                from modules import paths
                watarmark_path = paths.script_path+"/extensions/SadTalker/docs/sadtalker_logo.png"
            except:
                # get the root path of sadtalker.
                dir_path = os.path.dirname(os.path.realpath(__file__))
                watarmark_path = dir_path+"/../../docs/sadtalker_logo.png"

            subprocess.run(
                ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                 '-i', temp_file, '-i', watarmark_path,
                 '-filter_complex',
                 '[1]scale=100:-1[wm];[0][wm]overlay=(main_w-overlay_w)-10:10',
                 save_path],
                check=True,
            )
