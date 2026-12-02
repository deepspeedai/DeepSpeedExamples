# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The table scripts under DRY=1: every system prints one command, rdsp's flags parse with
train_vl.py, and every TorchTitan config they name exists in cord_qwen35.py."""

import importlib.util
import os
import re
import shlex
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
BENCH = os.path.join(ROOT, "bench", "compare")
SYSTEMS = [
    ("qwen35_35b.sh", ["rdsp"]),
    ("qwen35_35b.sh", ["rdsp-hf"]),
    ("qwen35_35b.sh", ["bridge"]),
    ("qwen35_35b.sh", ["torchtitan"]),
    ("qwen35_35b.sh", ["figure2-vision"]),
    ("qwen35_35b.sh", ["figure2-pp8"]),
    ("qwen35_27b.sh", ["rdsp"]),
    ("qwen35_27b.sh", ["rdsp-fp32"]),
    ("qwen35_27b.sh", ["rdsp-pp8"]),
    ("qwen35_27b.sh", ["rdsp-pp8-cut"]),
    ("qwen35_27b.sh", ["bridge"]),
    ("qwen35_27b.sh", ["torchtitan"]),
    ("qwen35_9b.sh", ["rdsp"]),
    ("qwen35_9b.sh", ["bridge"]),
    ("qwen35_9b.sh", ["torchtitan"]),
    ("mimo.sh", ["9b", "rdsp"]),
    ("mimo.sh", ["9b", "mimo"]),
    ("mimo.sh", ["27b", "rdsp"]),
    ("mimo.sh", ["27b", "mimo"]),
    ("mimo.sh", ["9b-10gpu", "rdsp"]),
    ("mimo.sh", ["9b-10gpu", "mimo"]),
]


def dry(script, args, **env):
    out = subprocess.run(
        ["bash", os.path.join(BENCH, script), *args],
        capture_output=True,
        text=True,
        env={**os.environ, "DRY": "1", "LAYOUT": "Et*9|t*9L", **env},
    )
    assert out.returncode == 0, out.stderr
    return [line for line in out.stdout.splitlines() if not line.startswith("LAYOUT=")]


def train_vl_parser():
    spec = importlib.util.spec_from_file_location("train_vl", os.path.join(ROOT, "train_vl.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


@pytest.mark.parametrize(
    "script,args", SYSTEMS, ids=lambda v: v if isinstance(v, str) else "-".join(v)
)
def test_every_system_prints_one_command(script, args):
    assert len(dry(script, args)) == 1


def train_vl_flags(command):
    """The flags a printed rdsp command gives train_vl.py: a recipe's own, then the extras."""
    words = shlex.split(command)
    recipe = next((w for w in words if w.startswith("recipes/")), None)
    if recipe is None:
        return words[words.index("train_vl.py") + 1 :]
    body = shlex.split(open(os.path.join(ROOT, recipe)).read().replace("\\\n", " "), comments=True)
    own = body[body.index("$ROOT/train_vl.py") + 1 : body.index("$@")]
    return own + words[words.index(recipe) + 1 :]


@pytest.mark.parametrize(
    "script,args", [s for s in SYSTEMS if s[1][-1].startswith(("rdsp", "figure2"))]
)
def test_rdsp_flags_parse(script, args):
    (command,) = dry(script, args)
    parsed = train_vl_parser().parse_args(train_vl_flags(command))
    assert parsed.rows * parsed.microbatches == 128  # every run trains 128 rows a step


def test_megatron_runs_join_the_other_nodes():
    (command,) = dry("qwen35_35b.sh", ["bridge"], NNODES="2", NODE_RANK="1", MASTER_ADDR="10.1.2.3")
    assert "--nnodes 2 --node_rank 1 --master_addr 10.1.2.3" in command


def test_the_27b_mimo_language_runs_on_node_0_and_vision_on_node_1():
    (node0,) = dry("mimo.sh", ["27b", "mimo"], NNODES="2", NODE_RANK="0")
    (node1,) = dry("mimo.sh", ["27b", "mimo"], NNODES="2", NODE_RANK="1")
    assert "--nproc_per_node 8" in node0 and "--nproc_per_node 1" in node1


def test_every_torchtitan_config_exists():
    titan = open(os.path.join(BENCH, "torchtitan", "cord_qwen35.py")).read()
    for script in ("qwen35_35b.sh", "qwen35_27b.sh", "qwen35_9b.sh"):
        (command,) = dry(script, ["torchtitan"])
        config = re.search(r"--config (\S+)", command).group(1)
        assert f"def {config}(" in titan, config
