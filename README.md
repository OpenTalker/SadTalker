<div align="center">

<img src='https://user-images.githubusercontent.com/4397546/229094115-862c747e-7397-4b54-ba4a-bd368bfe2e0f.png' width='500px'/>


<!--<h2> 😭 SadTalker： <span style="font-size:12px">Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation </span> </h2> -->

  <a href='https://arxiv.org/abs/2211.12194'><img src='https://img.shields.io/badge/ArXiv-PDF-red'></a> &nbsp; <a href='https://sadtalker.github.io'><img src='https://img.shields.io/badge/Project-Page-Green'></a> &nbsp; [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Winfredy/SadTalker/blob/main/quick_demo.ipynb) &nbsp; [![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/vinthony/SadTalker) &nbsp; [![sd webui-colab](https://img.shields.io/badge/Automatic1111-Colab-green)](https://colab.research.google.com/github/camenduru/stable-diffusion-webui-colab/blob/main/video/stable/stable_diffusion_1_5_video_webui_colab.ipynb) &nbsp; <br> [![Replicate](https://replicate.com/cjwbw/sadtalker/badge)](https://replicate.com/cjwbw/sadtalker) [![Discord](https://dcbadge.vercel.app/api/server/rrayYqZ4tf?style=flat)](https://discord.gg/rrayYqZ4tf)

<div>
    <a target='_blank'>Wenxuan Zhang <sup>*,1,2</sup> </a>&emsp;
    <a href='https://vinthony.github.io/' target='_blank'>Xiaodong Cun <sup>*,2</a>&emsp;
    <a href='https://xuanwangvc.github.io/' target='_blank'>Xuan Wang <sup>3</sup></a>&emsp;
    <a href='https://yzhang2016.github.io/' target='_blank'>Yong Zhang <sup>2</sup></a>&emsp;
    <a href='https://xishen0220.github.io/' target='_blank'>Xi Shen <sup>2</sup></a>&emsp; </br>
    <a href='https://yuguo-xjtu.github.io/' target='_blank'>Yu Guo<sup>1</sup> </a>&emsp;
    <a href='https://scholar.google.com/citations?hl=zh-CN&user=4oXBp9UAAAAJ' target='_blank'>Ying Shan <sup>2</sup> </a>&emsp;
    <a target='_blank'>Fei Wang <sup>1</sup> </a>&emsp;
</div>
<br>
<div>
    <sup>1</sup> Xi'an Jiaotong University &emsp; <sup>2</sup> Tencent AI Lab &emsp; <sup>3</sup> Ant Group &emsp; 
</div>
<br>
<i><strong><a href='https://arxiv.org/abs/2211.12194' target='_blank'>CVPR 2023</a></strong></i>
<br>
<br>


![sadtalker](https://user-images.githubusercontent.com/4397546/222490039-b1f6156b-bf00-405b-9fda-0c9a9156f991.gif)

<b>TL;DR: &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; single portrait image 🙎‍♂️  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; audio 🎤  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; =  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; talking head video 🎞.</b>

<br>

</div>



## Run locally

Start with a portrait and a short speech recording. Use files you have permission to process.

| Goal | Entry point | Output |
| --- | --- | --- |
| Try the bundled example | [Local demo](#python-311-on-apple-silicon-and-linux-x86-64) · `bash Start.command` | 256 crop in `results/<job-id>/` |
| Choose 512, a pose or a reference video | [Gradio](#webui-demos) · `python app_sadtalker.py` | `results/<job-id>/result.mp4` |
| Select a renderer, profile a run or name the output | [CLI](#cli-usage) · `python inference.py` with arguments | `results/<timestamp>.mp4` by default |

The local demo prepares its own 256 crop weights. For other modes, check [model requirements](#2-download-models) first.

## Highlights

- The license has been updated to Apache 2.0, and we've removed the non-commercial restriction
- **SadTalker has now officially been integrated into Discord, where you can use it for free by sending files. You can also generate high-quailty videos from text prompts. Join: [![Discord](https://dcbadge.vercel.app/api/server/rrayYqZ4tf?style=flat)](https://discord.gg/rrayYqZ4tf)**

- We've published a [stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) extension. Check out more details [here](docs/webui_extension.md). [Demo Video](https://user-images.githubusercontent.com/4397546/231495639-5d4bb925-ea64-4a36-a519-6389917dac29.mp4)

- Full image mode is now available! [More details...](https://github.com/OpenTalker/SadTalker#full-bodyimage-generation)

| still+enhancer in v0.0.1                 | still + enhancer   in v0.0.2       |   [input image @bagbag1815](https://twitter.com/bagbag1815/status/1642754319094108161) |
|:--------------------: |:--------------------: | :----: |
| <video  src="https://user-images.githubusercontent.com/48216707/229484996-5d7be64f-2553-4c9e-a452-c5cf0b8ebafe.mp4" type="video/mp4"> </video> | <video  src="https://user-images.githubusercontent.com/4397546/230717873-355b7bf3-d3de-49f9-a439-9220e623fce7.mp4" type="video/mp4"> </video>  | <img src='./examples/source_image/full_body_2.png' width='380'> 

- Several new modes (Still, reference, and resize modes) are now available!

- We're happy to see more community demos on [bilibili](https://search.bilibili.com/all?keyword=sadtalker), [YouTube](https://www.youtube.com/results?search_query=sadtalker) and [X (#sadtalker)](https://twitter.com/search?q=%23sadtalker&src).

## Changelog 

- **2026-12-24** · [Python 3.11 local demo](https://github.com/OpenTalker/SadTalker/pull/1073), [named outputs and optional TTS](https://github.com/OpenTalker/SadTalker/pull/1074), [PIRender and mixed precision](https://github.com/OpenTalker/SadTalker/pull/1075), [profiling and PowerShell downloads](https://github.com/OpenTalker/SadTalker/pull/1076), and [Gradio MPS, reference motion and checkpoint diagnostics](https://github.com/OpenTalker/SadTalker/pull/1077). The CLI and Gradio now accept pose styles 0–45. The 21-frame blink error is fixed.

The previous changelog can be found [here](docs/changlelog.md).

- __[2023.06.12]__: Added more new features in WebUI extension, see the discussion [here](https://github.com/OpenTalker/SadTalker/discussions/386).

- __[2023.06.05]__: Released a new 512x512px (beta) face model. Fixed some bugs and improve the performance.

- __[2023.04.15]__: Added a WebUI Colab notebook by [@camenduru](https://github.com/camenduru/): [![sd webui-colab](https://img.shields.io/badge/Automatic1111-Colab-green)](https://colab.research.google.com/github/camenduru/stable-diffusion-webui-colab/blob/main/video/stable/stable_diffusion_1_5_video_webui_colab.ipynb)

- __[2023.04.12]__: Added a more detailed WebUI installation document and fixed a problem when reinstalling.

- __[2023.04.12]__: Fixed the WebUI safe issues becasue of 3rd-party packages, and optimized the output path in `sd-webui-extension`.

- __[2023.04.08]__: In v0.0.2, we added a logo watermark to the generated video to prevent abuse. _This watermark has since been removed in a later release._

- __[2023.04.08]__: In v0.0.2, we added features for full image animation and a link to download checkpoints from Baidu. We also optimized the enhancer logic.

## To-Do

We're tracking new updates in [issue #280](https://github.com/OpenTalker/SadTalker/issues/280).

## Troubleshooting

If you have any problems, please read our [FAQs](docs/FAQ.md) before opening an issue.



## 1. Installation.

### Python 3.11 on Apple Silicon and Linux x86-64

Install Git, [uv](https://docs.astral.sh/uv/), FFmpeg with ffprobe, curl, shasum and a C++ toolchain. From a terminal:

```bash
git clone https://github.com/OpenTalker/SadTalker.git
cd SadTalker
bash Start.command
```

On macOS you can also double-click **Start.command** after installing the prerequisites. The launcher prepares `.venv-py311`, builds BasicSR from a pinned revision, checks dependencies, runs tests and opens a local browser tab. Later launches reuse the environment when the setup script and dependency file are unchanged.

In the browser, select `examples/source_image/happy1.png` and `examples/driven_audio/bus_chinese.wav`, then click **Generate**. The first generation downloads about 1.18 GB across four files, including detection and alignment weights. The demo checks file sizes and SHA-256 before using cached or downloaded weights. If verification fails, move the named file aside and retry.

For setup without launching the demo, run `bash scripts/setup-py311.sh`. For CLI or Gradio use, activate the environment in your terminal with `source .venv-py311/bin/activate`. Keep older installations separate. Linux x86-64 has been checked for dependency resolution only. GPU inference there requires a driver compatible with the CUDA 12.8 dependencies.

Coqui TTS is optional. The standalone Gradio app offers it on non-Windows systems when installed. It loads the model on first use. A TTS reference recording requires a compatible voice model and permission to use the voice. It is independent of the motion reference video.

The legacy requirements files now use the same [BasicSR revision](https://github.com/XPixelGroup/BasicSR/commit/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a)
as the quickstart. It still reports 1.4.2 but imports the supported torchvision
API. If upgrading an existing environment with the PyPI build, reinstall the
pinned archive after installing PyTorch, NumPy, setuptools, wheel and Cython:

```bash
python -m pip install --force-reinstall --no-deps --no-build-isolation "basicsr @ https://github.com/XPixelGroup/BasicSR/archive/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a.zip#sha256=06fb24dd8d4debc9cf9d502a9eb81164018911c8d82b30662e179583761613f0"
python -m pip check
```

The sections below cover older installation paths. Skip them if you used the Python 3.11 setup.

Community tutorials: [中文Windows教程 (Chinese Windows tutorial)](https://www.bilibili.com/video/BV1Dc411W7V6/) | [日本語コース (Japanese tutorial)](https://br-d.fanbox.cc/posts/5685086).

### Linux/Unix (legacy CUDA 11.3)

1. Install [Anaconda](https://www.anaconda.com/), Python and `git`.

2. Creating the env and install the requirements.
  ```bash
  git clone https://github.com/OpenTalker/SadTalker.git

  cd SadTalker 

  conda create -n sadtalker python=3.8

  conda activate sadtalker

  pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113

  conda install ffmpeg

  pip install -r requirements.txt

  ### Coqui TTS is optional for gradio demo. 
  ### pip install TTS

  ```  
### Windows

The Windows launcher uses a separate legacy environment. The PowerShell downloader was tested on macOS with PowerShell 7. A native Windows end-to-end run is still pending.

A video tutorial in chinese is available [here](https://www.bilibili.com/video/BV1Dc411W7V6/). You can also follow the following instructions:

1. Install [Python 3.8](https://www.python.org/downloads/windows/) and check "Add Python to PATH".
2. Install [git](https://git-scm.com/download/win) manually or using [Scoop](https://scoop.sh/): `scoop install git`.
3. Install `ffmpeg`, following [this tutorial](https://www.wikihow.com/Install-FFmpeg-on-Windows) or using [scoop](https://scoop.sh/): `scoop install ffmpeg`.
4. Download the SadTalker repository by running `git clone https://github.com/OpenTalker/SadTalker.git`.
5. In PowerShell, run `cd SadTalker` and then `.\scripts\download_models.ps1`. This downloads the standard 256 and 512 models, both mapping networks and the face alignment and detection weights. The script verifies SHA-256 and stops on a mismatched existing file. Optional enhancement and PIRender weights are separate. See [model downloads](#2-download-models) for manual installation.
6. Run `webui.bat` from the repository root to start the legacy Gradio launcher.

### macOS

A tutorial on installing SadTalker on macOS can be found [here](docs/install.md).

### Docker, WSL, etc

Please check out additional tutorials [here](docs/install.md).

## 2. Download Models

The local demo downloads only what it needs. For the full Gradio and CLI options, use the following guide.

| Option | Files under `checkpoints/` |
| --- | --- |
| 256 or 512 | `SadTalker_V0.0.2_256.safetensors` or `SadTalker_V0.0.2_512.safetensors` matching the selected size |
| FaceVid2Vid crop, extcrop or resize | `mapping_00229-model.pth.tar` |
| FaceVid2Vid full or extfull | `mapping_00109-model.pth.tar` |
| [PIRender](#optional-cli-rendering-modes) | `epoch_00190_iteration_000400000_checkpoint.pt` in addition to the selected size model |

On Linux or macOS, install `wget` and run `bash scripts/download_models.sh` from the repository root. It fetches both sizes, both mapping networks, detector and alignment weights, and GFPGAN enhancement assets. On Windows, run `.\scripts\download_models.ps1` from PowerShell for the six standard files without enhancement. Download PIRender separately.

If a model fails to load, verify its directory, filename and size. The CLI uses `--checkpoint_dir`. The extension reads `SADTALKER_CHECKPOINTS`. On Windows use `set "SADTALKER_CHECKPOINTS=C:\path to\checkpoints"` in the host batch file. The safetensors check validates the header and expected groups. The PowerShell downloader also checks SHA-256.

### Pre-Trained Models

* [Google Drive](https://drive.google.com/file/d/1gwWh45pF7aelNP_P78uDJL8Sycep-K7j/view?usp=sharing)
* [GitHub Releases](https://github.com/OpenTalker/SadTalker/releases)
* [Baidu (百度云盘)](https://pan.baidu.com/s/1kb1BCPaLOWX1JJb9Czbn6w?pwd=sadt) (Password: `sadt`)

<!-- TODO add Hugging Face links -->

### GFPGAN Offline Patch

* [Google Drive](https://drive.google.com/file/d/19AIBsmfcHW6BRJmeqSFlG5fL445Xmsyi?usp=sharing)
* [GitHub Releases](https://github.com/OpenTalker/SadTalker/releases)
* [Baidu (百度云盘)](https://pan.baidu.com/s/1P4fRgk9gaSutZnn8YW034Q?pwd=sadt) (Password: `sadt`)

<!-- TODO add Hugging Face links -->


<details><summary>Model Details</summary>


Model explains:

##### New version 
| Model | Description
| :--- | :----------
|checkpoints/mapping_00229-model.pth.tar | Pre-trained MappingNet in Sadtalker.
|checkpoints/mapping_00109-model.pth.tar | Pre-trained MappingNet in Sadtalker.
|checkpoints/SadTalker_V0.0.2_256.safetensors | packaged sadtalker checkpoints of old version, 256 face render).
|checkpoints/SadTalker_V0.0.2_512.safetensors | packaged sadtalker checkpoints of old version, 512 face render).
|gfpgan/weights | Face detection and enhanced models used in `facexlib` and `gfpgan`.
  
  
##### Old version
| Model | Description
| :--- | :----------
|checkpoints/auido2exp_00300-model.pth | Pre-trained ExpNet in Sadtalker.
|checkpoints/auido2pose_00140-model.pth | Pre-trained PoseVAE in Sadtalker.
|checkpoints/mapping_00229-model.pth.tar | Pre-trained MappingNet in Sadtalker.
|checkpoints/mapping_00109-model.pth.tar | Pre-trained MappingNet in Sadtalker.
|checkpoints/facevid2vid_00189-model.pth.tar | Pre-trained face-vid2vid model from [the reappearance of face-vid2vid](https://github.com/zhanglonghao1992/One-Shot_Free-View_Neural_Talking_Head_Synthesis).
|checkpoints/epoch_20.pth | Pre-trained 3DMM extractor in [Deep3DFaceReconstruction](https://github.com/microsoft/Deep3DFaceReconstruction).
|checkpoints/wav2lip.pth | Highly accurate lip-sync model in [Wav2lip](https://github.com/Rudrabha/Wav2Lip).
|checkpoints/shape_predictor_68_face_landmarks.dat | Face landmark model used in [dilb](http://dlib.net/). 
|checkpoints/BFM | 3DMM library file.  
|checkpoints/hub | Face detection models used in [face alignment](https://github.com/1adrianb/face-alignment).
|gfpgan/weights | Face detection and enhanced models used in `facexlib` and `gfpgan`.

The final folder will be shown as:

<img width="331" alt="image" src="https://user-images.githubusercontent.com/4397546/232511411-4ca75cbf-a434-48c5-9ae0-9009e8316484.png">


</details>

## 3. Quick Start

Please read our document on [best practices and configuration tips](docs/best_practice.md)

### WebUI Demos

**Online Demo**: [HuggingFace](https://huggingface.co/spaces/vinthony/SadTalker) | [SDWebUI-Colab](https://colab.research.google.com/github/camenduru/stable-diffusion-webui-colab/blob/main/video/stable/stable_diffusion_1_5_video_webui_colab.ipynb) | [Colab](https://colab.research.google.com/github/Winfredy/SadTalker/blob/main/quick_demo.ipynb)

**Local WebUI extension**: Please refer to [WebUI docs](docs/webui_extension.md).

After [setup](#python-311-on-apple-silicon-and-linux-x86-64) and [model preparation](#2-download-models), run the full standalone app:

```bash
source .venv-py311/bin/activate
python app_sadtalker.py
```

Choose a pose from 0 to 45. For motion transfer, expand **Reference motion (optional)** and select pose, blink or both. Use an MP4 with one clearly visible face throughout. Supply driving audio separately. In the CLI, use `--ref_pose path/to/video.mp4` and/or `--ref_eyeblink path/to/video.mp4`. Both options can point to the same file.

### Inference settings

The standalone Gradio app and CLI select CUDA, then Apple MPS, then CPU. Check the device line in the terminal. Use `--cpu` to force CPU in the CLI. On MPS some operators may fall back to CPU. If another app imports PyTorch before loading SadTalker, set `PYTORCH_ENABLE_MPS_FALLBACK=1` before starting that app.

### CLI usage

With the 256 crop weights available, try:

```bash
python inference.py --source_image examples/source_image/happy1.png \
  --driven_audio examples/driven_audio/bus_chinese.wav \
  --size 256 --preprocess crop --result_dir results --result_name demo.mp4 --profile
```

The CLI writes `results/demo.mp4` and refuses to overwrite an existing file. Omit `--result_name` for a timestamp. Add `--verbose` to keep intermediate files. Use a short spoken phrase for testing. Audio needs at least one frame (40 ms at 25 fps). One- and two-frame clips skip pose smoothing.

### Longer recordings

FaceVid2Vid and PIRender write each batch in playback order. Full-frame paste-back and enhancement also process one frame at a time. Leave space for temporary videos on disk. If memory is tight, try `--batch_size 1 --size 256` without enhancement. Audio features, coefficients and motion windows still grow with duration. The CLI accepts a complete recording and returns the final MP4 after muxing. It does not accept a live microphone stream.

Add `--profile` to print stage and cumulative wall-clock times for a CLI run, from model loading through saving the video. These are host timings, so asynchronous device work may finish in a later stage.

For a centered illustration where face detection fails, try `--preprocess full`. If no landmarks are found on the source image, this mode warns and uses the entire frame. Alignment and facial motion may be inaccurate. The default crop mode still requires a detectable face.

#### Optional CLI rendering modes

FaceVid2Vid in full precision remains the default. With the Python 3.11 environment and the standard SadTalker models installed, choose one of these options:

- Add `--half` to run the FaceVid2Vid generator in half precision on MPS or CUDA. Other stages keep full precision. Omit the flag if the output is unstable.
- Add `--facerender pirender` for faster previews. Download the [PIRender face checkpoint](https://drive.google.com/file/d/1-0xOf6g58OmtKtEWJlU3VlnfRqPN9Uq7/view) from [PIRender](https://github.com/RenYurui/PIRender#inference) and extract `epoch_00190_iteration_000400000_checkpoint.pt` directly into `checkpoints/`. Use `--size 256` or `--size 512`. At 512 the model estimates motion at 256 and warps and refines the 512 image. Expressions may differ and artifacts can appear around the teeth. This mode does not support `--half`.

```bash
python inference.py --source_image examples/source_image/happy1.png --driven_audio examples/driven_audio/bus_chinese.wav --size 512 --half
python inference.py --source_image examples/source_image/happy1.png --driven_audio examples/driven_audio/bus_chinese.wav --size 256 --facerender pirender
```

Both renderers accept `--input_yaw`, `--input_pitch` and `--input_roll` in degrees. For example, `--input_yaw -10 10` interpolates between the two angles. PIRender applies them to the 3D face coefficients before building motion windows. See [same-device timings and quality notes](https://github.com/OpenTalker/SadTalker/discussions/457).

##### Full body/image Generation:

Use `--preprocess full` to composite the rendered face into the source image. The following example needs the full-mode mapping model. Add `--enhancer gfpgan` if the optional enhancement weights are installed.

```bash
python inference.py --source_image examples/source_image/full_body_2.png \
  --driven_audio examples/driven_audio/bus_chinese.wav --still --preprocess full
```

See [best practices](docs/best_practice.md) for more examples.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{zhang2022sadtalker,
  title={SadTalker: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation},
  author={Zhang, Wenxuan and Cun, Xiaodong and Wang, Xuan and Zhang, Yong and Shen, Xi and Guo, Yu and Shan, Ying and Wang, Fei},
  journal={arXiv preprint arXiv:2211.12194},
  year={2022}
}
```

## Acknowledgements

Facerender code borrows heavily from [zhanglonghao's reproduction of face-vid2vid](https://github.com/zhanglonghao1992/One-Shot_Free-View_Neural_Talking_Head_Synthesis) and [PIRender](https://github.com/RenYurui/PIRender). We thank the authors for sharing their wonderful code. In training process, we also used the model from [Deep3DFaceReconstruction](https://github.com/microsoft/Deep3DFaceReconstruction) and [Wav2lip](https://github.com/Rudrabha/Wav2Lip). We thank for their wonderful work.

We also use the following 3rd-party libraries:

- **Face Utils**: https://github.com/xinntao/facexlib
- **Face Enhancement**: https://github.com/TencentARC/GFPGAN
- **Image/Video Enhancement**:https://github.com/xinntao/Real-ESRGAN

## Extensions:

- [SadTalker-Video-Lip-Sync](https://github.com/Zz-ww/SadTalker-Video-Lip-Sync) from [@Zz-ww](https://github.com/Zz-ww): SadTalker for Video Lip Editing

## Related Works
- [StyleHEAT: One-Shot High-Resolution Editable Talking Face Generation via Pre-trained StyleGAN (ECCV 2022)](https://github.com/FeiiYin/StyleHEAT)
- [CodeTalker: Speech-Driven 3D Facial Animation with Discrete Motion Prior (CVPR 2023)](https://github.com/Doubiiu/CodeTalker)
- [VideoReTalking: Audio-based Lip Synchronization for Talking Head Video Editing In the Wild (SIGGRAPH Asia 2022)](https://github.com/vinthony/video-retalking)
- [DPE: Disentanglement of Pose and Expression for General Video Portrait Editing (CVPR 2023)](https://github.com/Carlyx/DPE)
- [3D GAN Inversion with Facial Symmetry Prior (CVPR 2023)](https://github.com/FeiiYin/SPI/)
- [T2M-GPT: Generating Human Motion from Textual Descriptions with Discrete Representations (CVPR 2023)](https://github.com/Mael-zys/T2M-GPT)

## Disclaimer

This is not an official product of Tencent. 

```
1. Please carefully read and comply with the open-source license applicable to this code before using it. 
2. Please carefully read and comply with the intellectual property declaration applicable to this code before using it.
3. This open-source code runs completely offline and does not collect any personal information or other data. If you use this code to provide services to end-users and collect related data, please take necessary compliance measures according to applicable laws and regulations (such as publishing privacy policies, adopting necessary data security strategies, etc.). If the collected data involves personal information, user consent must be obtained (if applicable). Any legal liabilities arising from this are unrelated to Tencent.
4. Without Tencent's written permission, you are not authorized to use the names or logos legally owned by Tencent, such as "Tencent." Otherwise, you may be liable for legal responsibilities.
5. This open-source code does not have the ability to directly provide services to end-users. If you need to use this code for further model training or demos, as part of your product to provide services to end-users, or for similar use, please comply with applicable laws and regulations for your product or service. Any legal liabilities arising from this are unrelated to Tencent.
6. It is prohibited to use this open-source code for activities that harm the legitimate rights and interests of others (including but not limited to fraud, deception, infringement of others' portrait rights, reputation rights, etc.), or other behaviors that violate applicable laws and regulations or go against social ethics and good customs (including providing incorrect or false information, spreading pornographic, terrorist, and violent information, etc.). Otherwise, you may be liable for legal responsibilities.
```

LOGO: color and font suggestion: [ChatGPT](https://chat.openai.com), logo font: [Montserrat Alternates
](https://fonts.google.com/specimen/Montserrat+Alternates?preview.text=SadTalker&preview.text_type=custom&query=mont).

All the copyrights of the demo images and audio are from community users or the generation from stable diffusion. Feel free to contact us if you would like use to remove them.


<!-- Spelling fixed on Tuesday, September 12, 2023 by @fakerybakery (https://github.com/fakerybakery). These changes are licensed under the Apache 2.0 license. -->
