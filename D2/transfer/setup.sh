set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == arm64 ]] || { echo "Use native Apple Silicon Terminal"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv python install 3.12.13
envdir=SensorFault-Bench/.venv
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python 3.12.13 "$envdir"; fi
uv pip install --python "$envdir/bin/python" -r requirements.txt
uv pip check --python "$envdir/bin/python"
"$envdir/bin/python" -c 'import torch;print(torch.__version__);assert torch.backends.mps.is_available(), "MPS unavailable"'
