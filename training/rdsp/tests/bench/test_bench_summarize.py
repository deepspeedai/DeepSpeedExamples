# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""bench/common/summarize.py pairs each Megatron run with its rdsp run and
prints one results row per pair."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "common"))

import summarize  # noqa: E402


def _megatron_log(ms: float) -> str:
    return "".join(
        f" iteration {i + 1:8d}/      50 | consumed samples: {64 * (i + 1)} | "
        f"elapsed time per iteration (ms): {ms:.1f} | lm loss: 5.0E-01 |\n"
        for i in range(50)
    )


def _rdsp_log(ms: int) -> str:
    return "".join(
        f"step {i} loss 0.5000 {ms} ms 1 real tok/s 2 padded tok/s real 65000 supervised 13000\n"
        for i in range(50)
    )


def test_pairs_megatron_and_rdsp_logs(tmp_path, capsys):
    (tmp_path / "shared-megatron.log").write_text(_megatron_log(10000.0))
    (tmp_path / "shared-rdsp.log").write_text(_rdsp_log(8000))
    summarize.main([str(tmp_path)])
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if "TP2xPP2xDP2" in line)
    assert "10.00" in row and "8.00" in row and "-20%" in row
    per_gpu = row.split()[-2:]  # tokens/s per GPU: 64 rows x 2048 over 10 s / 8 s, 8 GPUs
    assert per_gpu == ["1638", "2048"]
    assert "TP4xPP2xDP1" not in out  # pairs without logs are left out


def test_tokens_per_second_follow_rows_and_sequence_length(tmp_path, capsys):
    (tmp_path / "shared-megatron.log").write_text(_megatron_log(10000.0))
    (tmp_path / "shared-rdsp.log").write_text(_rdsp_log(8000))
    summarize.main([str(tmp_path), "--rows", "128", "--seq", "1024"])
    row = next(line for line in capsys.readouterr().out.splitlines() if "TP2xPP2xDP2" in line)
    assert row.split()[-5:-3] == ["13107", "16384"]  # 128 x 1024 over 10 s and 8 s


def test_mimo_layout_gets_its_row_on_five_gpus(tmp_path, capsys):
    (tmp_path / "noncoloc-mimo.log").write_text(_megatron_log(10000.0))
    (tmp_path / "noncoloc-rdsp.log").write_text(_rdsp_log(8000))
    summarize.main([str(tmp_path)])
    row = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("vision 1 GPU + language TP2xDP2")
    )
    assert "-20%" in row and row.split()[-2:] == ["2621", "3277"]  # 64 x 2048 / 10 s, 8 s, 5 GPUs


def test_rdsp_only_layout_gets_a_row_without_megatron(tmp_path, capsys):
    """Colocated vision has no Megatron counterpart: its row shows rdsp alone."""
    (tmp_path / "coloc-rdsp.log").write_text(_rdsp_log(5000))
    summarize.main([str(tmp_path)])
    row = next(line for line in capsys.readouterr().out.splitlines() if "colocated" in line)
    assert "5.00" in row and row.count("-") >= 2
