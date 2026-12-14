#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Set up one GPU node with the versions the results were measured with.
#   bash bench/setup.sh              rdsp in $RDSP_VENV (default ~/venv) and the NeMo container
#   bash bench/setup.sh torchtitan   TorchTitan 3c36a77 in ~/torchtitan, its own venv ~/tt_venv
# Needs NVIDIA drivers, CUDA, Docker with the NVIDIA runtime, and uv (astral.sh/uv).
set -euxo pipefail
RDSP=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${RDSP_VENV:-$HOME/venv}
unset LD_LIBRARY_PATH   # some images' CUDA libraries break torch's cuDNN

if [ "${1:-}" = torchtitan ]; then
  [ -d ~/torchtitan ] || git clone https://github.com/pytorch/torchtitan ~/torchtitan
  git -C ~/torchtitan checkout 3c36a7767cf2222aa4e0d494463f486363c8df99
  uv venv -p 3.12 ~/tt_venv && . ~/tt_venv/bin/activate
  uv pip install --pre "torch==2.16.0.dev20261012" "torchvision==0.30.0.dev20261012" \
    --index-url https://download.pytorch.org/whl/nightly/cu130
  uv pip install -r ~/torchtitan/requirements.txt -r ~/torchtitan/.ci/docker/requirements-vlm.txt
  uv pip install --no-deps -e ~/torchtitan
  exit 0
fi

uv venv -p 3.12 "$VENV" && . "$VENV/bin/activate"
uv pip install "torch==2.13.0" "torchvision==0.28.0" "transformers==5.17.0" "ray==2.59.0" \
  "accelerate==1.15.0" cloudpickle safetensors datasets pillow ninja packaging numpy pytest
CUDA_HOME=/usr/local/cuda-$(python -c "import torch; print(torch.version.cuda)")
[ -d "$CUDA_HOME" ] || CUDA_HOME=/usr/local/cuda
echo "export CUDA_HOME=$CUDA_HOME" >> "$VENV/bin/activate"
export CUDA_HOME DS_BUILD_OPS=0
uv pip install --no-build-isolation \
  "git+https://github.com/deepspeedai/DeepSpeed.git@53a2ac44fb664bea838df3981ba4366b91643070"
uv pip install -e "$RDSP"
uv pip install "flash-linear-attention==0.5.2" "liger-kernel==0.8.4"
uv pip install --no-build-isolation "causal-conv1d==1.7.0"
${DOCKER:-sudo docker} pull nvcr.io/nvidia/nemo:26.08
