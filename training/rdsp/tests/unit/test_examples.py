# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Every example in examples/ trains what its recipe trains: the same model, stages, rows,
loss and DeepSpeed config."""

import importlib
import os
import shlex
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EXAMPLES = {
    "qwen35_9b": "qwen35-9b-vision4-pp6dp2.sh",
    "qwen35_27b": "qwen35-27b-vision2-pp7dp2.sh",
    "qwen35_35b_a3b": "qwen35-35b-a3b-vision4-pp6dp2.sh",
}


@pytest.fixture(scope="module")
def modules():
    sys.path.insert(0, os.path.join(ROOT, "examples"))
    try:
        yield importlib.import_module("common"), importlib.import_module("train_vl")
    finally:
        sys.path.remove(os.path.join(ROOT, "examples"))


def recipe_args(train_vl, recipe):
    text = open(os.path.join(ROOT, "recipes", recipe)).read().replace("\\\n", " ")
    words = shlex.split(text, comments=True)
    flags = words[words.index("$ROOT/train_vl.py") + 1 : words.index("$@")]
    return train_vl.build_parser().parse_args(flags)


@pytest.mark.parametrize("name,recipe", EXAMPLES.items())
def test_an_example_matches_its_recipe(modules, name, recipe):
    common, train_vl = modules
    example = importlib.import_module(name)
    args = recipe_args(train_vl, recipe)

    assert example.MODEL == args.model
    assert (example.ROWS, example.MICROBATCHES, common.SEQ) == (
        args.rows,
        args.microbatches,
        args.seq,
    )
    assert [(s.num_gpus, s.recompute) for s in example.STAGES] == [
        (s.num_gpus, s.recompute) for s in args.stage
    ]
    assert {s.zero_stage for s in args.stage} == {1} and args.cuts == "0,measured"
    assert common.LOSS == train_vl.loss_function(args)

    ours = common.deepspeed_config(example.ROWS, example.MICROBATCHES, lr=args.lr)
    theirs = train_vl.ds_config(args)
    assert ours["zero_optimization"].pop("stage") == 1  # the recipe sets it per stage
    theirs["zero_optimization"].pop("stage")
    assert ours == theirs
