# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The rdsp command: the layout rdsp train picks, the command it runs (which the training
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


def test_the_fewest_stages_that_fit_and_one_row_per_gpu():
    layout = cli.auto_layout([8, 8], params=9.4e9, gpu_gib=80)
    assert flag(layout.flags, "--stages") == "2"  # two 8-GPU stages, one per node
    assert int(flag(layout.flags, "--rows")) * int(flag(layout.flags, "--microbatches")) == 128


def test_a_bigger_model_gets_more_stages_and_recompute():
    layout = cli.auto_layout([8, 8], params=35e9, gpu_gib=80)
    assert flag(layout.flags, "--stages") == "8"
    assert "recompute=1" in " ".join(layout.flags)


def test_a_model_too_big_for_the_gpus_says_so():
    assert "may not fit" in cli.auto_layout([8], params=27e9, gpu_gib=80).why


def test_stages_never_span_nodes():
    layout = cli.auto_layout([4, 4, 4], params=1e9, gpu_gib=80)
    widths = {s.split("gpus=")[1].split(",")[0] for s in layout.flags if "gpus=" in s}
    assert widths == {"4"}


def test_one_gpu_trains_one_stage():
    assert flag(cli.auto_layout([1], params=0.6e9, gpu_gib=24).flags, "--stages") == "1"


def args(**kw):
    defaults = dict(model="Qwen/Qwen3.5-2B", dataset="cord-v2", steps=50, batch=None, extra=[])
    return types.SimpleNamespace(**{**defaults, **kw})


def test_a_vision_model_runs_train_vl_with_a_layout_it_parses(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, True, 2.3e9))
    command, env, why = cli.plan(args(), [8], 80.0)
    assert command[1].endswith("train_vl.py") and "--untie-embeddings" in command
    parser_of("train_vl.py").parse_args(command[2:])


def test_a_published_model_and_gpu_count_gets_the_published_layout(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, False, 35e9))
    command, env, why = cli.plan(args(model="Qwen/Qwen3.5-35B-A3B"), [8, 8], 80.0)
    assert "published" in why and env == {"RDSP_P2P_TIMEOUT_S": "900"}
    assert flag(command, "--cuts") == "0,measured"
    parser_of("train_vl.py").parse_args(command[2:])


def test_a_text_model_runs_train_py(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (False, False, 0.6e9))
    command, _, _ = cli.plan(args(model="Qwen/Qwen3-0.6B", dataset="wikitext"), [4], 24.0)
    assert command[1].endswith("train.py")
    parser_of("train.py").parse_args(command[2:])


def test_your_own_layout_replaces_the_picked_one(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, False, 9e9))
    extra = ["--stages", "2", "--stage", "0:gpus=8", "--stage", "1:gpus=8"]
    command, _, why = cli.plan(args(extra=extra), [8, 8], 80.0)
    assert why == "your layout" and command.count("--stages") == 1


@pytest.fixture
def quiet_setup(monkeypatch):
    monkeypatch.setattr(cli, "check_environment", lambda: [])
    monkeypatch.setattr(cli, "local_gpus", lambda: (8, 80.0))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ray")


def test_setup_starts_a_cluster(quiet_setup, capsys):
    assert cli.main(["setup", "--head", "--dry-run"]) == 0
    assert (
        "/usr/bin/ray start --disable-usage-stats --num-gpus=8 --head --port=6379"
        in capsys.readouterr().out
    )


def test_setup_joins_a_cluster_at_the_default_port(quiet_setup, capsys):
    assert cli.main(["setup", "--join", "10.0.0.5", "--dry-run"]) == 0
    assert "--address=10.0.0.5:6379" in capsys.readouterr().out


def test_a_cpu_run_trains_a_text_model_on_a_private_ray(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (False, True, 0.135e9))
    command, env, _ = cli.plan_cpu(args(model=cli.CPU_MODEL, dataset="synthetic", steps=5))
    assert command[1].endswith("train.py") and env == cli.CPU_ENV
    parsed = parser_of("train.py").parse_args(command[2:])
    assert parsed.dtype == "fp32" and parsed.stages == 2


def test_a_cpu_run_refuses_a_vision_model(monkeypatch):
    monkeypatch.setattr(cli, "model_info", lambda model: (True, False, 2e9))
    with pytest.raises(SystemExit, match="text models"):
        cli.plan_cpu(args())


def test_without_gpus_or_cpu_flag_train_stops(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cluster_nodes", lambda address: None)
    monkeypatch.setattr(cli, "local_gpus", lambda: (0, None))
    assert cli.main(["train", "--model", "Qwen/Qwen3-0.6B"]) == 1
    assert "rdsp train --cpu" in capsys.readouterr().err
