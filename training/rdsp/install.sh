#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Install rdsp, DeepSpeed and the training scripts' packages in a new Python 3.12 environment.
#   bash install.sh [environment folder, default .venv]
# Run it on every node. Then: source .venv/bin/activate && rdsp setup
set -euo pipefail
cd "$(dirname "$0")"
VENV=${1:-.venv}
if command -v uv > /dev/null; then
  uv venv --allow-existing -p 3.12 "$VENV"   # a rerun reuses it
  . "$VENV/bin/activate"
  uv pip install -e ".[gpu,train]"
else
  python3 -m venv "$VENV"
  . "$VENV/bin/activate"
  pip install --upgrade pip
  pip install -e ".[gpu,train]"
fi
echo
echo "Installed. Next: source $VENV/bin/activate && rdsp setup"
