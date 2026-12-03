# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""train_vl.py: --cuts, the optimizer flags, --moe-experts hf and the worker environment."""

import os
import sys

import pytest
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import ray_deepspeed_pipeline as rdsp  # noqa: E402
import train_vl  # noqa: E402

# train_vl.py --cuts: each spelling maps to one partition policy.


def test_balanced_measures_the_vision_ratio_from_the_first_step():
    policy = train_vl.partition_policy("balanced", ratio=lambda: 2.5)
    assert policy == rdsp.BalancedTransformerBlocks(vision_token_ratio=2.5)


@pytest.mark.parametrize("cuts", ["0,balanced", "0,measured"])
def test_zero_then_balanced_gives_the_encoder_its_own_stage(cuts):
    # 0,measured calibrates with this cut, then re-cuts the decoder stages
    policy = train_vl.partition_policy(cuts, ratio=lambda: 1 / 0)
    assert policy == rdsp.BalancedTransformerBlocks(vision_stage=True)


@pytest.mark.parametrize(
    "cuts,policy",
    [
        ("even", rdsp.UniformTransformerBlocks()),
        ("0,16", rdsp.ExplicitCuts((0, 16))),
        ("13", rdsp.ExplicitCuts((13,))),
    ],
)
def test_even_and_explicit_cuts(cuts, policy):
    assert train_vl.partition_policy(cuts, ratio=lambda: 1 / 0) == policy


def test_measured_calibrates_with_the_balanced_cut():
    policy = train_vl.partition_policy("measured", ratio=lambda: 2.5)
    assert policy == rdsp.BalancedTransformerBlocks(vision_token_ratio=2.5)


def test_calibration_measures_at_learning_rate_zero_and_shuts_down():
    """calibrated_policy: profiled steps on the run's own first batches, the
    engine shut down after, the estimate re-cut by what it measured."""
    args = train_vl.build_parser().parse_args(
        [
            "--cuts",
            "measured",
            "--calibration-steps",
            "3",
            "--microbatches",
            "2",
            "--drop-padding-mask",
        ]
    )
    assert train_vl.ds_config(args, lr=0.0)["optimizer"]["params"]["lr"] == 0.0
    assert train_vl.ds_config(args)["optimizer"]["params"]["lr"] == args.lr

    measured = rdsp.MeasuredStages(
        cuts=(3,), seconds=(2.0, 1.0), peak_gib=(1, 1), bytes_per_param=(1, 1), limit_gib=70
    )

    class Engine:
        shut = False

        def measure_stages(self, data_iter, steps, skip):
            self.read = list(data_iter)
            return measured

        def shutdown(self):
            self.shut = True

    import torch

    data = iter(
        [
            ({"input_ids": torch.ones(1, 4), "attention_mask": torch.ones(1, 4)}, i)
            for i in range(100)
        ]
    )
    engine = Engine()
    estimate = rdsp.BalancedTransformerBlocks(vision_token_ratio=2.5)
    policy = train_vl.calibrated_policy(args, engine, data, estimate)
    assert policy == rdsp.BalancedTransformerBlocks(vision_token_ratio=2.5, measured=measured)
    assert engine.shut
    assert [y for _, y in engine.read] == list(range(8))  # 3 steps and one read ahead
    assert all("attention_mask" not in x for x, _ in engine.read)


@pytest.mark.parametrize("flags", [["--calibration-steps", "1"], ["--optimizer-group-numel", "-5"]])
def test_out_of_range_numbers_are_refused_when_parsed(flags, capsys):
    # one calibration step leaves none to measure (the first is not counted)
    with pytest.raises(SystemExit):
        train_vl.build_parser().parse_args(flags)
    assert flags[0] in capsys.readouterr().err


# train_vl.py optimizer flags. --master-dtype bf16 sets DeepSpeed's two
# low-precision state keys and is refused wherever DeepSpeed would ignore them;
# --master-dtype remainder asks the stage adapter for RemainderAdamW under the
# same conditions; --fused-adam asks PyTorch's AdamW for its fused kernel.


STAGES = ["--stages", "2", "--stage", "0:gpus=4,tp=4,zero=1", "--stage", "1:gpus=4,tp=4,zero=1"]


def parse(*flags):
    return train_vl.build_parser().parse_args([*STAGES, *flags])


def test_fp32_is_the_default_and_adds_nothing():
    args = parse()
    assert args.master_dtype == "fp32"
    bf16 = train_vl.ds_config(args)["bf16"]
    assert "bf16_master_weights_and_grads" not in bf16 and "bf16_optimizer_states" not in bf16
    assert train_vl.optimizer_problem(args) is None


def test_bf16_sets_both_keys_and_leaves_grads_bf16():
    args = parse("--master-dtype", "bf16", "--grad-dtype", "bf16")
    conf = train_vl.ds_config(args)
    assert conf["bf16"]["bf16_master_weights_and_grads"] is True
    assert conf["bf16"]["bf16_optimizer_states"] is True
    assert "data_types" not in conf  # gradients accumulate in the model's bf16
    assert train_vl.optimizer_problem(args) is None


def test_remainder_asks_the_adapter_and_leaves_deepspeed_s_keys_alone():
    args = parse("--master-dtype", "remainder", "--grad-dtype", "bf16")
    conf = train_vl.ds_config(args)
    assert conf["rdsp_master_weights"] == "remainder"
    assert "bf16_master_weights_and_grads" not in conf["bf16"]
    assert "data_types" not in conf
    assert train_vl.optimizer_problem(args) is None
    assert "rdsp_master_weights" not in train_vl.ds_config(parse())


@pytest.mark.parametrize(
    "master,flags,needs",
    [
        ("bf16", [], "--grad-dtype bf16"),
        ("remainder", [], "--grad-dtype bf16"),
        ("bf16", ["--grad-dtype", "bf16", "--colocated-vision"], "replicated"),
    ],
)
def test_low_precision_masters_refused_where_deepspeed_would_keep_fp32(master, flags, needs):
    problem = train_vl.optimizer_problem(parse("--master-dtype", master, *flags))
    assert needs in problem and f"--master-dtype {master}" in problem


def test_remainder_master_works_with_colocated_vision():
    """The replicated encoder keeps fp32 master weights; the remainder master is as exact as
    fp32 (bf16 weight + 16-bit remainder), so the model trains as one fp32-master model."""
    args = parse("--master-dtype", "remainder", "--grad-dtype", "bf16", "--colocated-vision")
    assert train_vl.optimizer_problem(args) is None


@pytest.mark.parametrize("master", ["bf16", "remainder"])
@pytest.mark.parametrize(
    "stage,needs",
    [
        ("1:gpus=4,tp=4,zero=0", "stage 1 has 0"),
        ("1:gpus=4,tp=4", "stage 1 has 0"),  # inherits --zero's default 0
        ("1:gpus=4,tp=4,zero=1,offload=1", "offload"),
    ],
)
def test_low_precision_masters_need_zero_1_or_2_without_offload_on_every_stage(
    master, stage, needs
):
    args = train_vl.build_parser().parse_args(
        [
            "--stages",
            "2",
            "--stage",
            "0:gpus=4,tp=4,zero=1",
            "--stage",
            stage,
            "--master-dtype",
            master,
            "--grad-dtype",
            "bf16",
        ]
    )
    assert needs in train_vl.optimizer_problem(args)


def test_main_exits_before_loading_anything():
    with pytest.raises(SystemExit):
        train_vl.main([*STAGES, "--master-dtype", "bf16"])


def test_fused_adam_is_off_by_default_and_passed_to_torch_adamw_when_asked():
    assert "fused" not in train_vl.ds_config(parse())["optimizer"]["params"]
    params = train_vl.ds_config(parse("--fused-adam"))["optimizer"]["params"]
    assert params["fused"] is True and params["torch_adam"] is True
    assert train_vl.optimizer_problem(parse("--fused-adam")) is None
    assert train_vl.optimizer_problem(parse("--fused-adam", "--grad-dtype", "bf16")) is None


def test_fused_adam_refused_under_offload():
    args = train_vl.build_parser().parse_args(
        [
            "--stages",
            "2",
            "--stage",
            "0:gpus=4,tp=4,zero=1",
            "--stage",
            "1:gpus=4,tp=4,zero=1,offload=1",
            "--fused-adam",
        ]
    )
    assert "stage 1 offloads" in train_vl.optimizer_problem(args)


def test_stage_key_recompute_blocks():
    (stage,) = parse().stage[:1]
    assert stage.recompute_blocks is None
    args = train_vl.build_parser().parse_args(
        ["--stages", "1", "--stage", "0:gpus=8,tp=2,recompute_blocks=24"]
    )
    assert args.stage[0].recompute_blocks == 24 and not args.stage[0].recompute


# --moe-experts hf: Liger binds its fused-experts forward onto each routed-experts module
# instance (as liger_kernel's _bind_method_to_module does); restore_hf_experts removes that
# binding so the class's own forward runs again, and leaves every other patch alone.


class Experts(nn.Module):
    def forward(self, x):
        return x + 1


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts, self.shared = Experts(), Experts()


def bind(module, name, fn):  # liger_kernel.transformers.monkey_patch._bind_method_to_module
    module.__dict__[name] = fn.__get__(module, module.__class__)


def test_only_the_routed_experts_get_their_own_forward_back():
    model = nn.Sequential(Block(), Block())
    for block in model:
        bind(block.experts, "forward", lambda self, x: x * 100)
        bind(block.experts, "_get_name", lambda self: "LigerExperts")
        bind(block.shared, "forward", lambda self, x: x * 7)  # a SwiGLU patch: kept
        bind(block.shared, "_get_name", lambda self: "LigerQwen3MoeSwiGLUMLP")
    assert train_vl.restore_hf_experts(model) == 2
    x = torch.ones(2)
    for block in model:
        assert torch.equal(block.experts(x), x + 1)
        assert torch.equal(block.shared(x), x * 7)
    assert train_vl.restore_hf_experts(model) == 0


def test_flag_defaults_to_liger():
    args = train_vl.build_parser().parse_args([])
    assert args.moe_experts == "liger"
    assert train_vl.build_parser().parse_args(["--moe-experts", "hf"]).moe_experts == "hf"


def test_hf_experts_without_liger_is_refused():
    # without --liger nothing installs Liger's expert kernel: "hf" would silently do nothing
    parse = train_vl.build_parser().parse_args
    assert "--liger" in train_vl.experts_problem(parse(["--moe-experts", "hf"]))
    assert train_vl.experts_problem(parse(["--moe-experts", "hf", "--liger"])) is None
    assert train_vl.experts_problem(parse([])) is None


def test_main_exits_on_hf_experts_without_liger(capsys):
    with pytest.raises(SystemExit):
        train_vl.main(["--moe-experts", "hf"])
    assert "--moe-experts hf" in capsys.readouterr().err


# train_vl.worker_env: the driver's settings Ray gives every worker of the job, so actors
# on a cluster started apart from the driver (`ray start` on each of two nodes) see them.


def test_passes_what_actors_read_and_nothing_else():
    env = {
        "RDSP_PROFILE": "1",
        "RDSP_P2P_TIMEOUT_S": "600",
        "NCCL_SOCKET_IFNAME": "^lo,docker",
        "FI_PROVIDER": "efa",
        "HF_HOME": "/home/ubuntu/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DS_BUILD_OPS": "0",
        "CUDA_HOME": "/usr/local/cuda-13.0",
        "LD_LIBRARY_PATH": "/opt/amazon/ofi-nccl/lib",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "HOME": "/home/ubuntu",
        "PATH": "/usr/bin",
        "RAY_ADDRESS": "auto",
    }
    got = train_vl.worker_env(env)
    assert got == {
        k: env[k]
        for k in (
            "RDSP_PROFILE",
            "RDSP_P2P_TIMEOUT_S",
            "NCCL_SOCKET_IFNAME",
            "FI_PROVIDER",
            "HF_HOME",
            "PYTORCH_CUDA_ALLOC_CONF",
            "DS_BUILD_OPS",
            "CUDA_HOME",
            "LD_LIBRARY_PATH",
        )
    }


def test_credentials_stay_on_the_driver():
    # Ray stores a job's runtime_env with the job, where others can read it
    env = {
        "HF_TOKEN": "hf_x",
        "HF_HUB_TOKEN": "hf_y",
        "HUGGING_FACE_HUB_TOKEN": "hf_z",
        "RDSP_API_KEY": "k",
        "TORCH_SECRET": "s",
        "HF_HOME": "/hf",
        "HF_HUB_OFFLINE": "1",
    }
    assert train_vl.worker_env(env) == {"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1"}


def test_ray_gets_an_nsight_config_only_when_asked():
    environ = {"HF_HOME": "/x", "RDSP_NSIGHT": '{"t": "cuda,nvtx", "c": "cudaProfilerApi"}'}
    env = train_vl.ray_runtime_env(environ)
    assert env["_nsight"] == {"t": "cuda,nvtx", "c": "cudaProfilerApi"}
    assert env["env_vars"] == train_vl.worker_env(environ)
    assert "_nsight" not in train_vl.ray_runtime_env({"HF_HOME": "/x"})


# --cuts auto: equal stages timed first, then the vision encoder on a stage sized by the times


def test_auto_gives_the_vision_encoder_a_stage_sized_by_the_times():
    from ray_deepspeed_pipeline.config import MeasuredStages

    stages = [f"{s}:gpus=2,tp=1,zero=1,recompute=1" for s in range(8)]
    args = train_vl.build_parser().parse_args(
        ["--stages", "8", "--cuts", "auto", "--rows", "2", "--microbatches", "64"]
        + [w for s in stages for w in ("--stage", s)]
    )
    ones = (1,) * 8
    # stage 0: 3 decoder blocks at 1 s each, plus 13 s of vision encoder
    equal = MeasuredStages((3, 9, 15, 21, 27, 33, 38), (16, 6, 6, 6, 6, 6, 5.5, 3), ones, ones, 70)
    vision = MeasuredStages((0, 7, 14, 21, 28, 35), (7,) * 7, ones[:7], ones[:7], 70)
    timings = [equal, vision]

    class Engine:
        stage_blocks = [(0, 3), (3, 9), (9, 15), (15, 21), (21, 27), (27, 33), (33, 38), (38, 40)]

        def measure_stages(self, data, steps, skip):
            return timings.pop(0)

        def shutdown(self):
            pass

    policy = train_vl.auto_policy(
        args, lambda partition, conf: Engine(), rdsp.BalancedTransformerBlocks(), lambda: iter([])
    )
    assert [s.num_gpus for s in args.stage] == [4] + [2] * 6  # the published 35B layout
    assert (args.stages, args.rows, args.microbatches) == (7, 4, 32)
    assert policy.vision_stage and policy.measured is vision
