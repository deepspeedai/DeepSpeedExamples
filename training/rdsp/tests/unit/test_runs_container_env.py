# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/common/runs.sh container(): CONTAINER_ENV's KEY=VALUE pairs reach the container."""

import os
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = os.path.join(ROOT, "bench", "common", "runs.sh")


def docker_args(tmp_path, **env):
    script = (
        f'eval "$(awk \'/^container\\(\\)/,/^}}/\' "{RUNS}")"; '
        'sudo() { [ "$1" = docker ] && echo "$@"; return 0; }; '
        'MULTI=""; WORK=/w; RDSP=/r; IMAGE=img; container "echo hi"'
    )
    out = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "HOME": str(tmp_path), **env},
    )
    return out.stdout


def test_container_env_pairs_become_docker_env(tmp_path):
    out = docker_args(tmp_path, CONTAINER_ENV="NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0")
    assert "-e NVLINK_DOMAIN_SIZE=8 -e USE_MNNVL=0" in out


def test_no_container_env_adds_nothing(tmp_path):
    assert "NVLINK" not in docker_args(tmp_path)
