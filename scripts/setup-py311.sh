#!/usr/bin/env bash
# Separate from the historical CUDA and WebUI extension environments.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64|Linux-x86_64) ;;
    *) echo "Supported targets are macOS arm64 and Linux x86_64." >&2; exit 1 ;;
esac
for tool in uv ffmpeg ffprobe curl shasum; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
venv="${OPENTALKER_VENV:-.venv-py311}"
if [[ -e "$venv" && ! -f "$venv/.opentalker" ]]; then
    echo "Choose a fresh OPENTALKER_VENV directory to avoid mixing environments." >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# The PyPI release of BasicSR 1.4.2 imports a removed torchvision module.
revision=8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a
digest=06fb24dd8d4debc9cf9d502a9eb81164018911c8d82b30662e179583761613f0
curl -fsSL --retry 3 "https://codeload.github.com/XPixelGroup/BasicSR/zip/$revision" -o "$tmp/basicsr.zip"
echo "$digest  $tmp/basicsr.zip" | shasum -a 256 -c -
if [[ ! -f "$venv/.opentalker" ]]; then
    uv venv --python 3.11 "$venv"
    touch "$venv/.opentalker"
fi
py="$venv/bin/python"
export PATH="$(cd "$venv/bin" && pwd):$PATH"
export BASICSR_EXT=False
uv pip install -p "$py" setuptools==80.10.2 wheel==0.48.0 cython==3.3.2
uv build --wheel --no-build-isolation -p "$py" "$tmp/basicsr.zip" -o "$tmp/wheels"
uv pip install -p "$py" \
    "$tmp"/wheels/basicsr-*.whl -r requirements-py311.txt
uv pip check -p "$py"
PYTORCH_ENABLE_MPS_FALLBACK=1 GRADIO_ANALYTICS_ENABLED=False "$py" -m unittest discover -s tests -v
shasum -a 256 requirements-py311.txt scripts/setup-py311.sh > "$venv/.ready"
