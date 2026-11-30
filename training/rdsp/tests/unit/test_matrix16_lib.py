# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/matrix16/lib.sh: the helpers configs.tsv's commands call, one per framework.
DRY=1 prints what a helper would launch instead of launching it."""

import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LIB = os.path.join(ROOT, "bench", "matrix16", "lib.sh")
CONFIGS = os.path.join(ROOT, "bench", "matrix16", "configs.tsv")


def dry(tmp_path, call, model="Qwen3.5-27B", framework="rdsp", id="x", **env):
    log = tmp_path / "logs" / "final" / model.removeprefix("Qwen3.5-") / framework / f"{id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)  # as run.sh makes it before each run
    out = subprocess.run(
        ["bash", "-c", f'. "{LIB}" && {call}'],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "DRY": "1",
            "MODEL": model,
            "LOG": str(log),
            "STEPS": "50",
            **env,
        },
    )
    return out.returncode, out.stdout + out.stderr, log


def test_rows_come_from_the_128_row_export(tmp_path):
    code, out, _ = dry(tmp_path, 'm16_setup && echo "$DATA $GBS"')
    assert code == 0, out
    assert out.split() == [f"exported:{tmp_path}/mimo/cord_steps-Qwen3.5-27B-128", "128"]


def test_rdsp_pp8(tmp_path):
    code, out, log = dry(tmp_path, "m16_rdsp_pp8", id="pp8")
    assert code == 0, out
    assert out.startswith("rdsp pp8 --stages 8 --cuts measured --stage 0:gpus=2,tp=1,zero=1")
    assert out.count("--stage ") == 8
    assert "--rows 2 --microbatches 64" in out


def test_rdsp_rows_per_microbatch(tmp_path):
    code, out, _ = dry(tmp_path, "m16_rdsp_pp8", M16_ROWS="4")
    assert code == 0, out
    assert "--rows 4 --microbatches 32" in out


@pytest.mark.parametrize("k,stages", [(2, 8), (4, 7), (8, 5)])
def test_rdsp_vision_stage(tmp_path, k, stages):
    code, out, _ = dry(tmp_path, f"m16_rdsp_vision {k}")
    assert code == 0, out
    assert f"--stages {stages} --cuts 0,measured --stage 0:gpus={k},tp=1,zero=1" in out
    assert out.count("--stage ") == stages
    assert f"--rows {k} --microbatches {128 // k}" in out


def stage0(out):
    return next(f for f in out.split() if f.startswith("0:gpus="))


@pytest.mark.parametrize("recompute", ["0", "1"])
def test_rdsp_vision_only_stage_keeps_its_activations(tmp_path, recompute):
    """The first stage holds the vision encoder alone (9B, vision on 4 GPUs: 4.5 GB of 80 at
    its peak with recompute): recomputing it reran its forward inside every backward of the
    pacing stage for memory it never needed. RECOMPUTE=1 still covers the language stages."""
    code, out, _ = dry(tmp_path, "m16_rdsp_vision 4", RECOMPUTE=recompute)
    assert code == 0, out
    assert "recompute" not in stage0(out)
    assert ("recompute=1" in out) == (recompute == "1")


def test_rdsp_vision_only_stage_recomputes_when_asked(tmp_path):
    code, out, _ = dry(tmp_path, "m16_rdsp_vision 4", VISION_RC="1")
    assert code == 0, out
    assert stage0(out).endswith(",recompute_blocks=0")


def test_rdsp_vision_stage_compiles_its_encoder_when_asked(tmp_path):
    code, out, _ = dry(tmp_path, "m16_rdsp_vision 4", VISION_COMPILE="1")
    assert code == 0, out
    assert stage0(out).endswith(",compile_vision=1")
    code, out, _ = dry(tmp_path, "m16_rdsp_vision 4")
    assert "compile" not in out


def test_rdsp_vision_stage_rejects_an_uneven_split(tmp_path):
    code, out, _ = dry(tmp_path, "m16_rdsp_vision 3")
    assert code != 0 and "does not split" in out


def test_rdsp_flags_pass_through(tmp_path):
    code, out, _ = dry(tmp_path, "m16_rdsp --stages 3 --cuts 0", id="raw")
    assert code == 0, out
    assert out.strip() == "rdsp raw --stages 3 --cuts 0"


def test_bridge(tmp_path):
    code, out, log = dry(
        tmp_path, "m16_bridge 4 4 train.micro_batch_size=2", framework="bridge", id="tp4pp4"
    )
    assert code == 0, out
    assert "both.sh env" in out and out.rstrip().endswith("fetch " + str(log))
    for part in [
        "CUSTOM_NAME=tp4pp4",
        "CUSTOM_TP=4",
        "CUSTOM_PP=4",
        f"LOGS={log.parent}",
        "RECIPE=qwen35_vl_27b_sft_16gpu_h100_bf16_config",
        "GBS=128",
        "STEPS=50",
        "train.micro_batch_size=2",
        "runs.sh custom-megatron",
    ]:
        assert part in out
    assert "model.sequence_parallel=false" not in out


@pytest.mark.parametrize("replay", [None, "1"])
def test_bridge_replay_reaches_both_nodes(tmp_path, replay):
    env = {} if replay is None else {"BRIDGE_REPLAY": replay}
    code, out, _ = dry(tmp_path, "m16_bridge 1 1", framework="bridge", **env)
    assert code == 0, out
    assert f"BRIDGE_REPLAY={replay or 0} " in out


def test_bridge_tp1_turns_sequence_parallel_off(tmp_path):
    code, out, _ = dry(tmp_path, "m16_bridge 1 2", framework="bridge")
    assert code == 0, out
    assert "model.sequence_parallel=false" in out


def test_titan(tmp_path):
    code, out, log = dry(
        tmp_path,
        "m16_titan qwen35_9b_cord_fsdp16_bf16",
        model="Qwen3.5-9B",
        framework="titan",
        id="fsdp16",
        MB_ROWS="2",
    )
    assert code == 0, out
    for part in [
        "both.sh env",
        "MODEL=Qwen3.5-9B",
        "EXPORT_NAME=cord_steps-Qwen3.5-9B-128",
        "NAME=-fsdp16",
        "MB_ROWS=2",
        "run_two_node.sh run qwen35_9b_cord_fsdp16_bf16",
    ]:
        assert part in out
    assert f"copy {log.parent}/run-qwen35_9b_cord_fsdp16_bf16-fsdp16-node0.log {log}" in out


def test_mimo(tmp_path):
    code, out, log = dry(
        tmp_path,
        "m16_mimo tp=1,pp=1,dp=8,rank_offset=8 tp=4,pp=2,dp=1,rank_offset=0 1 8 8",
        framework="mimo",
        id="v8",
    )
    assert code == 0, out
    for part in [
        "MIMO_PATCH=1",
        "MIMO_NAME=v8",
        "MIMO_GPUS=16",
        "MIMO_MBS=1",
        "MIMO_NPROC0=8",
        "MIMO_NPROC1=8",
        "MIMO_IMAGES=tp=1,pp=1,dp=8,rank_offset=8",
        "MIMO_LANGUAGE=tp=4,pp=2,dp=1,rank_offset=0",
        "runs.sh mimo-layout",
    ]:
        assert part in out
    assert out.rstrip().endswith("fetch " + str(log))


def test_bridge_skips_nan_checks_as_the_blog_runs_did(tmp_path):
    code, out, _ = dry(tmp_path, "m16_bridge 4 1", framework="bridge")
    assert code == 0, out
    for part in [
        "rerun_state_machine.check_for_nan_in_loss=false",
        "ddp.check_for_nan_in_grad=false",
        "dataset.num_workers=8",
    ]:
        assert part in out


def test_unsupported_records_its_cause(tmp_path):
    code, out, log = dry(
        tmp_path,
        'm16_unsupported "no MoE checkpoint conversion in 26.08"',
        framework="mimo",
        id="m35",
        DRY="",
    )
    assert code != 0
    assert log.read_text().strip() == "NotSupportedError: no MoE checkpoint conversion in 26.08"


def test_bridge_recompute_reaches_megatron(tmp_path):
    code, out, _ = dry(tmp_path, "m16_bridge 4 4", framework="bridge", RECOMPUTE="1")
    assert code == 0, out
    assert (
        "model.recompute_granularity=full model.recompute_method=uniform "
        "model.recompute_num_layers=1"
    ) in out
    code, out, _ = dry(tmp_path, "m16_bridge 4 4", framework="bridge")
    assert "recompute_granularity=full" not in out


def test_bridge_uses_its_fused_cross_entropy(tmp_path):
    # the perf recipes' default; the SFT recipes keep an FP32 vocabulary-sized buffer
    code, out, _ = dry(tmp_path, "m16_bridge 4 1", framework="bridge")
    assert "model.cross_entropy_fusion_impl=te" in out


def test_bridge_container_env_reaches_both_nodes(tmp_path):
    code, out, _ = dry(
        tmp_path,
        "m16_bridge 1 2",
        framework="bridge",
        CONTAINER_ENV="NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0",
    )
    assert code == 0, out
    assert "CONTAINER_ENV=NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0" in out


def test_mimo_settings_reach_both_nodes(tmp_path):
    # both.sh hands node 2 only the command, so every setting rides inside it
    code, out, _ = dry(
        tmp_path,
        "m16_mimo tp=1,pp=1,dp=1,rank_offset=8 tp=4,pp=2,dp=1,rank_offset=0 2 8 1",
        framework="mimo",
        MIMO_RECOMPUTE="1",
    )
    assert code == 0, out
    assert "MIMO_RECOMPUTE=1" in out
    # 8 data workers, as Bridge runs (MIMO's launcher defaults to 2)
    assert "MIMO_EXTRA=--num-workers 8" in out
    assert "MIMO_REPLAY=0" in out  # images prepared while training, unless asked


def test_mimo_replay_reaches_both_nodes_and_the_container(tmp_path):
    code, out, _ = dry(
        tmp_path,
        "m16_mimo tp=1,pp=1,dp=8,rank_offset=8 tp=1,pp=1,dp=8,rank_offset=0 8 8 8",
        framework="mimo",
        MIMO_REPLAY="1",
    )
    assert code == 0, out
    assert "MIMO_REPLAY=1" in out
    runs = open(os.path.join(ROOT, "bench", "common", "runs.sh")).read()
    assert "MIMO_REPLAY=${MIMO_REPLAY:-0}" in runs


def listed(run_id):
    for line in open(CONFIGS):
        fields = line.rstrip("\n").split("\t", 4)
        if fields[0] == run_id:
            return fields
    raise KeyError(run_id)


def test_listed_35b_bridge_layout_reaches_megatron_quoted(tmp_path):
    # Hydra gets the layout as one quoted value, as in the blog's 35B Bridge command
    run_id, model, framework, _, command = listed("b35b-pp2ep8")
    code, out, _ = dry(tmp_path, command, model="Qwen3.5-35B-A3B", framework=framework, id=run_id)
    assert code == 0, out
    assert "\"model.pipeline_model_parallel_layout='Et*17|t*23L'\"" in out


def test_listed_27b_bridge_runs_rdsps_measured_cut(tmp_path):
    run_id, model, framework, _, command = listed("b27b-pp8-rdspcut-mbs1")
    rdsp_log = tmp_path / "logs" / "final" / "27B" / "rdsp" / "r27b-pp8.log"
    rdsp_log.parent.mkdir(parents=True, exist_ok=True)
    rdsp_log.write_text(
        "stages (blocks): ((0, 1), (1, 10), (10, 20), (20, 29), (29, 38), (38, 47), "
        "(47, 57), (57, 64))\n"
    )
    code, out, _ = dry(tmp_path, command, model="Qwen3.5-27B", framework=framework, id=run_id)
    assert code == 0, out
    assert "\"model.pipeline_model_parallel_layout='Et|t*9|t*10|t*9|t*9|t*9|t*10|t*7L'\"" in out
    assert "recompute_granularity=full" in out and "dist.use_tp_pp_dp_mapping=true" in out
