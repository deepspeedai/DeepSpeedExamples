# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The rdsp command: the parallelism rdsp train picks, the command it runs (which the training
script must parse), and the Ray command rdsp setup runs. No cluster or GPU needed."""

import importlib.util
import os
import types

import pytest

from ray_deepspeed_pipeline import cli

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def parser_of(script):
    spec = importlib.util.spec_from_file_location(script[:-3], os.path.join(ROOT, script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def flag(flags, name):
    return flags[flags.index(name) + 1]


def test_a_small_model_gets_one_stage_and_data_parallel_copies():
    par = cli.choose_parallelism([8], params=0.6e9, device_gib=80)
    assert (par.pp, par.tp, par.dp) == (1, 1, 8)


def test_a_bigger_model_gets_the_fewest_stages_that_fit():
    par = cli.choose_parallelism([8, 8], params=9.4e9, device_gib=80)
    assert (par.pp, par.dp) == (2, 8) and par.gib <= 0.5 * 80


def test_stages_stay_inside_a_node():
    par = cli.choose_parallelism([4, 4, 4], params=20e9, device_gib=80)
    assert 4 % (par.tp * par.dp) == 0


def test_given_sizes_fill_in_the_rest_and_must_multiply_to_the_devices():
    assert cli.choose_parallelism([8], 7e9, 80, pp=2).dp == 4
    assert cli.choose_parallelism([8], 7e9, 80, pp=2, tp=2).dp == 2
    with pytest.raises(SystemExit, match="not 8 devices"):
        cli.choose_parallelism([8], 7e9, 80, pp=3, dp=2)


def test_a_model_too_big_says_so():
    assert "does not fit" in cli.choose_parallelism([8], 27e9, 80).why


def test_cpu_processes_share_the_machines_memory():
    small = cli.choose_parallelism([2], 0.135e9, 24, state_bytes=cli.CPU_BYTES, shared_memory=True)
    larger = cli.choose_parallelism([2], 0.6e9, 24, state_bytes=cli.CPU_BYTES, shared_memory=True)
    assert (small.pp, small.dp) == (1, 2) and (larger.pp, larger.dp) == (2, 1)


def test_every_copy_gets_one_row_and_every_stage_two_microbatches():
    par = cli.choose_parallelism([8], 7e9, 80, pp=4)
    flags = cli.layout_flags(par, batch=4, cpu=False)
    assert flag(flags, "--rows") == "2" and flag(flags, "--microbatches") == "8"


def args(**kw):
    defaults = dict(
        model="Qwen/Qwen3-0.6B",
        data=None,
        pipeline_parallel_size=None,
        tensor_parallel_size=1,
        data_parallel_size=None,
        cpu=False,
        tune=False,
        steps=50,
        batch_size=None,
        seq_len=None,
        lr=1e-5,
        extra=[],
    )
    return types.SimpleNamespace(**{**defaults, **kw})


def test_a_text_model_runs_train_py_with_flags_it_parses(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (False, True, 0.6e9))
    command, env, summary = cli.plan(args(), [8], 80.0)
    assert command[1].endswith("train.py") and env == {} and "pp=1" in summary
    parser_of("train.py").parse_args(command[2:])


def test_a_vision_model_runs_train_vl_and_unties_across_stages(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, True, 2.3e9))
    command, _, _ = cli.plan(args(model="Qwen/Qwen3.5-2B", pipeline_parallel_size=2), [8], 80.0)
    assert command[1].endswith("train_vl.py") and "--untie-embeddings" in command
    parser_of("train_vl.py").parse_args(command[2:])


@pytest.mark.parametrize("vision,cuts", [(True, "auto"), (False, "measured")])
def test_tune_times_the_stages_first(monkeypatch, vision, cuts):
    monkeypatch.setattr(cli, "model_info", lambda model: (vision, False, 9e9))
    command, _, summary = cli.plan(args(tune=True, pipeline_parallel_size=2), [8], 80.0)
    assert flag(command, "--cuts") == cuts and "Tuning" in summary
    parser_of("train_vl.py" if vision else "train.py").parse_args(command[2:])


def test_a_cpu_run_uses_fp32_its_own_ray_and_a_share_of_the_cores(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (False, True, 0.6e9))
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 10)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    command, env, _ = cli.plan(args(cpu=True), [2], 24.0)
    assert env == {"RAY_ADDRESS": "local", "DS_ACCELERATOR": "cpu", "OMP_NUM_THREADS": "5"}
    parsed = parser_of("train.py").parse_args(command[2:])
    assert parsed.dtype == "fp32" and parsed.data == "synthetic"
    assert "procs=1" in flag(command, "--stage") and "gpus" not in " ".join(command)


def test_a_cpu_run_refuses_a_vision_model(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, False, 2e9))
    with pytest.raises(SystemExit, match="text models"):
        cli.plan(args(cpu=True), [2], 24.0)


def test_without_gpus_or_cpu_flag_train_stops(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cluster_nodes", lambda address: None)
    monkeypatch.setattr(cli, "local_gpus", lambda: (0, None))
    assert cli.main(["train", "Qwen/Qwen3-0.6B"]) == 1
    assert "--cpu" in capsys.readouterr().err


def test_the_model_is_the_argument_and_parallelism_takes_vllm_style_flags():
    parsed = cli.build_parser().parse_args(["train", "Qwen/Qwen3-0.6B", "-pp", "2", "-tp", "2"])
    assert parsed.model == "Qwen/Qwen3-0.6B"
    assert (parsed.pipeline_parallel_size, parsed.tensor_parallel_size) == (2, 2)


@pytest.fixture
def quiet_setup(monkeypatch):
    monkeypatch.setattr(cli, "check_environment", lambda: [])
    monkeypatch.setattr(cli, "local_gpus", lambda: (8, 80.0))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ray")


def test_setup_starts_a_cluster(quiet_setup, capsys):
    assert cli.main(["setup", "--head", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "/usr/bin/ray start --disable-usage-stats --num-gpus=8 --head --port=6379" in out


def test_setup_joins_a_cluster_at_the_default_port(quiet_setup, capsys):
    assert cli.main(["setup", "--join", "10.0.0.5", "--dry-run"]) == 0
    assert "--address=10.0.0.5:6379" in capsys.readouterr().out


def test_flags_after_a_double_dash_go_to_the_training_script(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "train", lambda parsed: seen.append(parsed) or 0)
    assert cli.main(["train", "M", "-pp", "2", "--", "--zero", "2"]) == 0
    assert seen[0].pipeline_parallel_size == 2 and seen[0].extra == ["--zero", "2"]


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "auth_token"
    monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", str(path))
    monkeypatch.delenv("RAY_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("RAY_AUTH_MODE", raising=False)
    monkeypatch.setattr(cli, "node_ip", lambda: "10.0.0.5")
    return path


def test_the_first_node_prints_its_token_in_the_join_command(token_file):
    assert cli.join_command(6379) == "rdsp setup --join 10.0.0.5:6379"
    token_file.write_text("secret\n")
    assert cli.join_command(6379) == "rdsp setup --join 10.0.0.5:6379 --token secret"


def test_no_token_when_token_authentication_is_off(token_file, monkeypatch):
    token_file.write_text("secret")
    monkeypatch.setenv("RAY_AUTH_MODE", "disabled")
    assert "--token" not in cli.join_command(6379)


def test_joining_passes_the_token_to_ray_and_keeps_it(quiet_setup, token_file, monkeypatch):
    seen = {}

    def run(command, env=None):
        seen.update(command=command, env=env)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", run)
    assert cli.main(["setup", "--join", "10.0.0.5", "--token", "secret"]) == 0
    assert seen["env"]["RAY_AUTH_TOKEN"] == "secret"
    assert token_file.read_text() == "secret" and token_file.stat().st_mode & 0o777 == 0o600


def test_a_dry_run_hides_the_token(quiet_setup, token_file, capsys):
    assert cli.main(["setup", "--join", "10.0.0.5", "--token", "secret", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "RAY_AUTH_TOKEN=<token>" in out and "secret" not in out


def test_a_refused_join_says_what_to_check(quiet_setup, token_file, monkeypatch, capsys):
    monkeypatch.setattr(
        cli.subprocess, "run", lambda c, env=None: types.SimpleNamespace(returncode=1)
    )
    assert cli.main(["setup", "--join", "10.0.0.5"]) == 1
    assert "--token" in capsys.readouterr().err
