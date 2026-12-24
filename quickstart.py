"""Local, single-job demo. The full inference CLI remains available."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

import gradio as gr

ASSETS = [
    ('checkpoints/mapping_00229-model.pth.tar', 155521183, 'https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00229-model.pth.tar'),
    ('checkpoints/SadTalker_V0.0.2_256.safetensors', 725066984, 'https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/SadTalker_V0.0.2_256.safetensors'),
    ('gfpgan/weights/alignment_WFLW_4HG.pth', 193670248, 'https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth'),
    ('gfpgan/weights/detection_Resnet50_Final.pth', 109497761, 'https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth'),
]


def missing():
    todo = []
    for name, size, url in ASSETS:
        dest = Path(name)
        if dest.exists() and dest.stat().st_size != size:
            raise gr.Error(f'{dest} has an unexpected size. Back it up before retrying.')
        if not dest.exists():
            todo.append((dest, size, url))
    return todo


def prepare(progress):
    todo = missing()
    for i, (dest, size, url) in enumerate(todo):
        progress(0.5 * i / len(todo), desc=f'Preparing {dest.name} ({i+1}/{len(todo)})')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            part = dest.with_name(dest.name + '.part')
            subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', str(part), url],
                           check=True)
            if part.stat().st_size != size:
                raise gr.Error(f'Incomplete download of {dest.name}. Retry to resume.')
            part.rename(dest)


def generate(face, audio, progress=gr.Progress()):
    if not face or not audio:
        raise gr.Error('Choose a source and a speech recording first.')
    prepare(progress)
    progress(0.5, desc='Running inference locally')
    job = uuid.uuid4().hex
    result = Path('results') / job
    result.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / (job + Path(face).suffix.lower())
        shutil.copyfile(face, src)
        wav = Path(tmp) / 'speech.wav'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', audio, '-vn',
                        '-ar', '16000', '-ac', '1', str(wav)], check=True)
        subprocess.run([sys.executable, 'inference.py', '--source_image', str(src),
                        '--driven_audio', str(wav), '--size', '256', '--preprocess', 'crop',
                        '--result_dir', str(result)], check=True)
    videos = list(result.glob('*.mp4'))
    if not videos:
        raise gr.Error('No output video. Check face visibility and the terminal log.')
    return str(videos[0])


def build():
    with gr.Blocks(analytics_enabled=False, title='SadTalker') as app:
        gr.Markdown('# SadTalker\nLocal demo · 1.18 GB of release files on first use. '
                    'Cached files are reused. Some detectors may fetch additional weights. '
                    'Use inputs you have permission to process.')
        with gr.Row():
            with gr.Column():
                face = gr.Image(type='filepath', sources=['upload'], label='Portrait')
                audio = gr.Audio(type='filepath', sources=['upload'], label='Speech')
                button = gr.Button('Generate', variant='primary')
            video = gr.Video(label='Result')
        button.click(generate, [face, audio], video, concurrency_limit=1)
    return app


if __name__ == '__main__':
    build().queue().launch(server_name='127.0.0.1', share=False, inbrowser=True)
