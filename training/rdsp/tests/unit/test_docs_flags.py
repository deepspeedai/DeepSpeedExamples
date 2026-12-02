# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Every flag the docs pass to train_vl.py, train.py, a recipe or the rdsp command exists in
its parser, in fenced code blocks and in inline code alike. Inline code that starts with a
flag (`--cuts balanced`) must be a flag of one of them."""

import glob
import importlib.util
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DOCS = [os.path.join(ROOT, "README.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")))
_SCRIPT = re.compile(r"(train_vl\.py|train\.py|recipes/[\w.-]+\.sh)")
_FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")
_RDSP = re.compile(r"\brdsp (setup|nodes|train)\b")


def _cli_options(command: str) -> set[str]:
    from ray_deepspeed_pipeline.cli import build_parser

    subparsers = next(a for a in build_parser()._actions if a.dest == "command")
    return set(subparsers.choices[command]._option_string_actions)


def _parser(script: str):
    spec = importlib.util.spec_from_file_location(script[:-3], os.path.join(ROOT, script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def _script_of(target: str) -> str:
    """The Python script a doc command runs: itself, or the one a recipe calls."""
    if not target.startswith("recipes/"):
        return target
    with open(os.path.join(ROOT, target)) as f:
        return _SCRIPT.search(f.read().split("exec ", 1)[1]).group(1)


def _commands(text: str):
    """Commands in fenced blocks (continuation lines joined) and inline code."""
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
        yield from block.replace("\\\n", " ").splitlines()
    yield from re.findall(r"(?<!`)`([^`\n]+)`(?!`)", re.sub(r"```.*?```", "", text, flags=re.S))


def documented_flags():
    """(doc, script, flag) for every flag written after a script on one command."""
    found = set()
    for doc in DOCS:
        with open(doc) as f:
            text = f.read()
        for command in _commands(text):
            match = _SCRIPT.search(command)
            if match is None:
                continue
            rest = command[match.end() :].split("#", 1)[0]
            for flag in _FLAG.findall(rest):
                found.add((os.path.basename(doc), _script_of(match.group(1)), flag))
    return sorted(found)


def bare_flags():
    """(doc, flag) for inline code that starts with a flag and names no script."""
    found = set()
    for doc in DOCS:
        with open(doc) as f:
            text = re.sub(r"```.*?```", "", f.read(), flags=re.S)
        for span in re.findall(r"(?<!`)`(--[^`\n]+)`(?!`)", text):
            if _SCRIPT.search(span) is None:
                found.update((os.path.basename(doc), flag) for flag in _FLAG.findall(span))
    return sorted(found)


def rdsp_flags():
    """(doc, subcommand, flag) for every flag after `rdsp <subcommand>`, up to a `--`."""
    found = set()
    for doc in DOCS:
        with open(doc) as f:
            text = f.read()
        for command in _commands(text):
            match = _RDSP.search(command)
            if match is not None:
                rest = command[match.end() :].split("#", 1)[0].split(" -- ")[0]
                found.update(
                    (os.path.basename(doc), match.group(1), f) for f in _FLAG.findall(rest)
                )
    return sorted(found)


@pytest.mark.parametrize("doc,command,flag", rdsp_flags())
def test_every_rdsp_flag_exists(doc, command, flag):
    assert flag in _cli_options(command), f"{doc}: rdsp {command} has no {flag}"


def test_docs_document_flags():
    assert documented_flags()  # the scanner finds the docs' commands
    assert len(bare_flags()) >= 10


@pytest.mark.parametrize("doc,script,flag", documented_flags())
def test_every_documented_flag_exists(doc, script, flag):
    options = set(_parser(script)._option_string_actions)
    assert flag in options, f"{doc}: {script} has no {flag}"


@pytest.mark.parametrize("doc,flag", bare_flags())
def test_every_inline_flag_exists(doc, flag):
    options = set(_parser("train_vl.py")._option_string_actions) | set(
        _parser("train.py")._option_string_actions
    )
    options |= set().union(*(_cli_options(c) for c in ("setup", "nodes", "train")))
    assert flag in options, f"{doc}: no training script or rdsp command has {flag}"
