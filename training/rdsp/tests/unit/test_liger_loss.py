# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""The choice of the stage loss: Liger's kernel where a rank holds the whole vocabulary. Liger
itself is not installed here, so a stand-in computes what its kernel documents."""

import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import train_vl  # noqa: E402
from ray_deepspeed_pipeline.vocab_parallel import VocabShard  # noqa: E402


@pytest.fixture
def liger(monkeypatch):
    calls = []

    class LigerCrossEntropyLoss:
        def __init__(self, ignore_index, reduction):
            calls.append(reduction)
            self.ignore_index, self.reduction = ignore_index, reduction

        def __call__(self, logits, target):
            # per token, rounded to the logits' dtype as the kernel's output is
            loss = F.cross_entropy(
                logits.float(), target, ignore_index=self.ignore_index, reduction="none"
            )
            return loss.to(logits.dtype)

    transformers = types.ModuleType("liger_kernel.transformers")
    transformers.LigerCrossEntropyLoss = LigerCrossEntropyLoss
    monkeypatch.setitem(sys.modules, "liger_kernel", types.ModuleType("liger_kernel"))
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", transformers)
    return calls


def _batch():
    g = torch.Generator().manual_seed(0)
    logits = (torch.randn(1, 64, 100, generator=g) * 3).bfloat16()
    labels = torch.randint(0, 100, (1, 64), generator=g)
    labels[0, :10] = -100
    return logits, labels


def test_it_sums_the_per_token_losses_in_fp32(liger):
    logits, labels = _batch()
    want = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, 100),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    got = train_vl.sharded_loss_sum_liger(logits, labels)
    assert liger == ["none"]
    assert got.dtype is torch.float32
    assert torch.allclose(got, want, rtol=5e-3)


def test_a_vocabulary_shard_takes_the_sharded_loss(liger, monkeypatch):
    logits, labels = _batch()
    logits.vocab_shard = VocabShard(0, object())
    monkeypatch.setattr(train_vl.rdsp, "next_token_loss_sum", lambda logits, labels: "sharded")
    assert train_vl.sharded_loss_sum_liger(logits, labels) == "sharded"
    assert liger == []


def test_liger_and_sharded_loss_together_choose_it():
    def chosen(flags):
        args = train_vl.build_parser().parse_args(flags)
        return train_vl.loss_function(args).sum_fn

    assert chosen(["--sharded-loss", "--liger"]) is train_vl.sharded_loss_sum_liger
    assert chosen(["--sharded-loss"]) is train_vl.rdsp.next_token_loss_sum
    assert chosen(["--liger"]) is train_vl.token_loss_sum_liger
    assert train_vl.sharded_loss_sum_liger.takes_vocab_shards
