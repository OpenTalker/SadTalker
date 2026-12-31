### macOS

On Apple Silicon, start with the [Python 3.11 quickstart](../README.md#python-311-on-apple-silicon-and-linux-x86-64).
It includes a tested PyTorch pair and builds BasicSR from a verified source archive.

#### Legacy Conda setup

The historical instructions below targeted an M1 Mac on macOS 13.3.
They have not been retested on current macOS.

```bash
git clone https://github.com/OpenTalker/SadTalker.git
cd SadTalker 
conda create -n sadtalker python=3.8
conda activate sadtalker
# install pytorch 2.0
pip install torch torchvision torchaudio
conda install ffmpeg
# If building wheels stalls, update the packaging tools in this environment.
# python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install dlib # macOS needs to install the original dlib.
```

### Windows Native

- Make sure you have `ffmpeg` in the `%PATH%` as suggested in [#54](https://github.com/Winfredy/SadTalker/issues/54), following [this](https://www.geeksforgeeks.org/how-to-install-ffmpeg-on-windows/) tutorial to install `ffmpeg` or using scoop.


### Windows WSL


- Make sure the environment: `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`


### Docker Installation

A community Docker image by [@thegenerativegeneration](https://github.com/thegenerativegeneration) is available on the [Docker hub](https://hub.docker.com/repository/docker/wawa9000/sadtalker), which can be used directly:
```bash
docker run --gpus "all" --rm -v $(pwd):/host_dir wawa9000/sadtalker \
    --driven_audio /host_dir/deyu.wav \
    --source_image /host_dir/image.jpg \
    --expression_scale 1.0 \
    --still \
    --result_dir /host_dir
```

