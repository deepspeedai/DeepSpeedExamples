# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/common/two_node.sh picks each model's Bridge recipe and log suffix, and
bench/torchtitan/cord_qwen35.py builds the 16-GPU configs the matrix runs (imported
against stand-ins for TorchTitan, which CPU test machines do not have)."""

import ast
import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TWO_NODE = os.path.join(ROOT, "bench", "common", "two_node.sh")
TITAN = os.path.join(ROOT, "bench", "torchtitan", "cord_qwen35.py")


def sourced(tmp_path, model):
    out = subprocess.run(
        ["bash", "-c", f'. "{TWO_NODE}" && echo "$RECIPE $LOGS_SUFFIX"'],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "HOME": str(tmp_path), "MODEL": model},
    )
    return out.stdout.split()


@pytest.mark.parametrize(
    "model,recipe,suffix",
    [
        ("Qwen3.5-9B", "qwen35_vl_9b_sft_4gpu_h100_bf16_config", "-9b"),
        ("Qwen3.5-27B", "qwen35_vl_27b_sft_16gpu_h100_bf16_config", "-27b"),
    ],
)
def test_two_node_recipe_and_suffix(tmp_path, model, recipe, suffix):
    assert sourced(tmp_path, model) == [recipe, suffix]


def test_two_node_35b_keeps_no_suffix(tmp_path):
    assert sourced(tmp_path, "Qwen3.5-35B-A3B") == ["qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config"]


class _Made:
    """What a stand-in TorchTitan class returns: its name and the arguments it got."""

    def __init__(self, kind, args, kwargs):
        self.kind, self.args = kind, args
        self.__dict__.update(kwargs)


class _Stub:
    """A stand-in for any TorchTitan name: calling it records the call; attributes
    (Foo.Config) are stand-ins too."""

    def __init__(self, name):
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        return _Made(self.__name__, args, kwargs)

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Stub(f"{self.__name__}.{attr}")


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub(name)


@pytest.fixture
def titan(monkeypatch):
    """bench/torchtitan/cord_qwen35.py imported against stand-ins for TorchTitan and
    cord_data, so its config functions run on a CPU without TorchTitan installed."""
    tree = ast.parse(open(TITAN).read())
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            for i in range(1, len(parts) + 1):
                name = ".".join(parts[:i])
                monkeypatch.setitem(sys.modules, name, _StubModule(name))
    sys.modules["torchtitan.models.qwen3_5"].QWEN3_5_SPECIAL_TOKENS = {}
    # the model's layers, for the MoE configs that switch the router's balancing loss off
    sys.modules["torchtitan.models.qwen3_5"].build_model_config = lambda *args, **kwargs: _Made(
        "build_model_config", args, {**kwargs, "layers": []}
    )
    sys.modules["cord_data"].ROWS_PER_STEP = 128
    monkeypatch.setenv("EXPORTED", "/rows")
    monkeypatch.setenv("HF_ASSETS", "/weights")
    monkeypatch.delenv("MB_ROWS", raising=False)
    spec = importlib.util.spec_from_file_location("cord_qwen35_under_test", TITAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name,tp,shard",
    [
        ("qwen35_9b_cord_fsdp16_bf16", 1, 16),
        ("qwen35_9b_cord_fsdp16_rc_bf16", 1, 16),
        ("qwen35_9b_cord_tp2fsdp8_bf16", 2, 8),
        ("qwen35_9b_cord_tp4fsdp4_bf16", 4, 4),
    ],
)
def test_titan_9b_configs(titan, name, tp, shard):
    config = getattr(titan, name)()
    assert config.model.args[0] == "9B"
    assert config.parallelism.tensor_parallel_degree == tp
    assert config.parallelism.data_parallel_shard_degree == shard
    assert tp * shard == 16
    # rows dealt to as many copies as FSDP has, as Megatron deals them
    assert config.dataloader.data_parallel == shard
    # gradients reduced in bf16, as Bridge and rdsp send theirs
    assert config.training.mixed_precision_reduce == "bfloat16"
    assert config.training.num_tokens_per_train_step == 128 * 2048


def test_titan_9b_rc_recomputes_every_block(titan):
    assert titan.qwen35_9b_cord_fsdp16_rc_bf16().activation_checkpoint.kind == "FullAC.Config"
    assert titan.qwen35_9b_cord_fsdp16_bf16().activation_checkpoint is None


@pytest.mark.parametrize(
    "name",
    [
        "qwen35_27b_cord_fsdp16_bf16",
        "qwen35_27b_cord_fsdp16_rc_bf16",
        "qwen35_27b_cord_fsdp16_ffnrc_bf16",
    ],
)
def test_titan_27b_16gpu_configs(titan, name):
    config = getattr(titan, name)()
    assert config.model.args[0] == "27B"
    assert config.parallelism.data_parallel_shard_degree == 16
    assert config.training.mixed_precision_reduce == "bfloat16"


@pytest.mark.parametrize("rows,tokens", [(None, 2048), ("2", 4096), ("4", 8192)])
def test_titan_rows_per_microbatch_from_env(titan, monkeypatch, rows, tokens):
    # MB_ROWS (default 1): rows each GPU runs per microbatch, for the 1/2/4-row search
    if rows:
        monkeypatch.setenv("MB_ROWS", rows)
    config = titan.qwen35_9b_cord_fsdp16_bf16()
    assert config.training.num_tokens_per_microbatch_per_dp_rank == tokens


@pytest.mark.parametrize(
    "name,flavor,shard,replicate,ep,full_ac",
    [
        ("qwen35_35b_a3b_cord_fsdp16_ep8_rc_bf16", "35B-A3B", 16, 1, 8, True),
        ("qwen35_35b_a3b_cord_fsdp16_ep16_bf16", "35B-A3B", 16, 1, 16, False),
        ("qwen35_35b_a3b_cord_fsdp16_ep16_rc_bf16", "35B-A3B", 16, 1, 16, True),
        ("qwen35_9b_cord_hsdp2x8_bf16", "9B", 8, 2, 1, False),
        ("qwen35_27b_cord_hsdp2x8_rc_bf16", "27B", 8, 2, 1, True),
    ],
)
def test_titan_audit_layouts(titan, name, flavor, shard, replicate, ep, full_ac):
    config = getattr(titan, name)()
    p = config.parallelism
    assert config.model.args[0] == flavor
    assert p.data_parallel_shard_degree == shard
    assert getattr(p, "data_parallel_replicate_degree", 1) == replicate
    assert getattr(p, "expert_parallel_degree", 1) == ep
    # every GPU is one data-parallel copy: 16 copies take the step's rows
    assert config.dataloader.data_parallel == 16
    assert config.training.mixed_precision_reduce == "bfloat16"
    ac = config.activation_checkpoint
    assert (ac is not None and ac.kind == "FullAC.Config") == full_ac


def test_titan_9b_keeps_gathered_weights_for_backward(titan):
    config = titan.qwen35_9b_cord_fsdp16_noreshard_bf16()
    assert config.parallelism.fsdp_reshard_after_forward == "never"
    assert config.parallelism.data_parallel_shard_degree == 16
    assert config.training.mixed_precision_reduce == "bfloat16"


@pytest.mark.parametrize(
    "name",
    [
        "qwen35_9b_cord_fsdp16_bf16",
        "qwen35_27b_cord_fsdp16_rc_bf16",
        "qwen35_35b_a3b_cord_fsdp16_ep8_bf16",
    ],
)
def test_titan_tracing_off(titan, name):
    # TorchTitan's NCCL flight recorder and structured logging off, as Bridge's NaN checks are
    config = getattr(titan, name)()
    assert config.comm.trace_buf_size == 0
    assert config.debug.enable_structured_logging is False


def test_every_listed_titan_config_builds(titan):
    # every TorchTitan config the matrix's run list names exists and builds
    listed = os.path.join(ROOT, "bench", "matrix16", "configs.tsv")
    names = re.findall(r"m16_titan (\w+)", open(listed).read())
    assert names
    for name in names:
        config = getattr(titan, name)()
        assert config.training.mixed_precision_reduce == "bfloat16", name
