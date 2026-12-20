"""Install and run the repository's declarative commit-time guard.

Rules are intentionally limited to static checks over the Git index. The
guard never executes commands declared by a repository rule.

Boundary:
- Owns loading the shared rule format, checking the candidate index, and
  installing the local commit-msg adapter; it excludes repository-specific
  policy decisions and semantic review.
- `COMMIT_GUARD.json` owns target rules; `registry/standards.yaml` owns their
  applicability; the generated `.git/hooks/commit-msg` delegates here.
- Keep installation and evaluation together because they share one rule
  contract and travel as one standard-owned file, avoiding version skew.
- Reconsider the boundary if target rules need executable actions, a new
  schema dependency, or independent release cadence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

GIT = shutil.which("git")
RULE_FILE = "COMMIT_GUARD.json"
HOOK_NAME = "commit-msg"
HOOK_MARKER = "tas-repository-standard-commit-guard:v1"
HOOK_BACKUP = "commit-msg.before-tas-repository-standard"
MAX_RULES = 64
MAX_TEXT_BYTES = 1_000_000


class GuardError(Exception):
    """Configuration or repository state cannot be checked safely."""


def _git_options(root: Path) -> dict[str, Any]:
    if not GIT or not os.path.isabs(GIT):
        raise GuardError("Git must resolve to an absolute executable path")
    # executable selects the actual Git installation, independent of argv[0].
    return {"executable": GIT, "cwd": root, "capture_output": True}


def _repo_root(path: Path) -> Path:
    result = subprocess.run(
        ["/usr/bin/git", "rev-parse", "--show-toplevel"],
        check=True,
        **_git_options(path.resolve()),
    )
    return Path(result.stdout.decode("utf-8").strip()).resolve()


def _relative_path(value: Any, where: str) -> str:
    invalid = {"\x00", "\r", "\n", "\t"}
    if not isinstance(value, str) or not value or not invalid.isdisjoint(value):
        raise GuardError(f"{where}: expected a non-empty repository-relative path")
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise GuardError(f"{where}: unsafe repository-relative path {value!r}")
    normalized = candidate.as_posix()
    if normalized != value or "\\" in value or value.startswith(":"):
        raise GuardError(f"{where}: use a normalized Git path: {value!r}")
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise GuardError(f"{where}: expected a non-empty string")
    return value


def _items(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise GuardError(f"{where}: expected a non-empty list")
    return value


def _validate_paths(paths: Any, where: str) -> None:
    for index, path in enumerate(_items(paths, where)):
        _relative_path(path, f"{where}[{index}]")


def _validate_rule(rule: dict[str, Any], where: str) -> None:
    kind = rule.get("kind")
    if not isinstance(kind, str):
        raise GuardError(f"{where}.kind: expected a string")
    common = {"id", "kind", "message"}
    expected = {
        "required-paths": common | {"paths"},
        "one-of-path-sets": common | {"sets"},
        "required-text": common | {"path", "text"},
    }.get(kind)
    if expected is None:
        raise GuardError(f"{where}.kind: unsupported rule kind {kind!r}")
    if set(rule) - expected or expected - {"message"} - set(rule):
        raise GuardError(f"{where}: fields do not match kind {kind!r}")
    if "message" in rule:
        _string(rule["message"], f"{where}.message")

    if kind == "required-paths":
        _validate_paths(rule["paths"], f"{where}.paths")
    elif kind == "one-of-path-sets":
        for index, paths in enumerate(_items(rule["sets"], f"{where}.sets")):
            _validate_paths(paths, f"{where}.sets[{index}]")
    else:
        _relative_path(rule["path"], f"{where}.path")
        _string(rule["text"], f"{where}.text")


def _validate_config(config: Any) -> list[dict[str, Any]]:
    if not isinstance(config, dict) or set(config) != {"schema_version", "rules"}:
        raise GuardError("COMMIT_GUARD.json must contain only schema_version and rules")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise GuardError("COMMIT_GUARD.json schema_version must be 1")
    rules = config["rules"]
    if not isinstance(rules, list) or not 1 <= len(rules) <= MAX_RULES:
        raise GuardError(f"rules must contain 1 to {MAX_RULES} entries")

    seen: set[str] = set()
    for index, rule in enumerate(rules):
        where = f"rules[{index}]"
        if not isinstance(rule, dict):
            raise GuardError(f"{where}: expected an object")
        rule_id = _string(rule.get("id"), f"{where}.id")
        if rule_id in seen:
            raise GuardError(f"{where}: duplicate rule id {rule_id!r}")
        seen.add(rule_id)
        _validate_rule(rule, where)
    return rules


def _load_rules(
    root: Path,
    config_path: Path,
    *,
    working_tree: bool,
) -> list[dict[str, Any]]:
    try:
        if working_tree:
            resolved = config_path.resolve(strict=True)
            if not resolved.is_relative_to(root.resolve()):
                raise GuardError(f"rule file escapes the repository: {config_path}")
            raw = config_path.read_text(encoding="utf-8")
        else:
            relative = config_path.relative_to(root).as_posix()
            _relative_path(relative, "rule file")
            raw = _index_text(root, relative)
    except OSError as exc:
        raise GuardError(f"cannot read {config_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise GuardError(f"rule file is not UTF-8 text: {config_path}") from exc
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GuardError(f"invalid JSON in {config_path}: {exc}") from exc
    return _validate_config(config)


def _index_paths(root: Path) -> Counter[bytes]:
    result = subprocess.run(
        ["/usr/bin/git", "ls-files", "-z"],
        check=True,
        **_git_options(root),
    )
    return Counter(result.stdout.split(b"\0"))


def _index_text(root: Path, path: str) -> str:
    # Request exactly one stage-zero entry. Validation excludes newlines.
    info = subprocess.run(
        ["/usr/bin/git", "cat-file", "--batch-check"],
        input=f":0:{path}\n".encode(),
        check=True,
        **_git_options(root),
    ).stdout.split()
    if len(info) != 3 or info[1] != b"blob" or not info[2].isdigit():
        raise GuardError(f"cannot read indexed file {path}")
    oid, _, raw_size = info
    size = int(raw_size)
    if size > MAX_TEXT_BYTES:
        raise GuardError(
            f"required-text rule file exceeds {MAX_TEXT_BYTES} bytes: {path}",
        )
    # Read the sized object even if another writer stages a different file.
    result = subprocess.run(
        ["/usr/bin/git", "cat-file", "--batch"],
        input=oid + b"\n",
        check=True,
        **_git_options(root),
    )
    header, _, data = result.stdout.partition(b"\n")
    if header != b" ".join(info) or len(data) != size + 1:
        raise GuardError(f"cannot read indexed file {path}")
    try:
        return data[:-1].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GuardError(f"required-text rule file is not UTF-8 text: {path}") from exc


def _working_text(root: Path, path: str) -> str:
    target = root / path
    try:
        resolved = target.resolve(strict=True)
        if not resolved.is_relative_to(root.resolve()):
            raise GuardError(f"required-text rule path escapes the repository: {path}")
        size = target.stat().st_size
        if size > MAX_TEXT_BYTES:
            raise GuardError(
                f"required-text rule file exceeds {MAX_TEXT_BYTES} bytes: {path}",
            )
        return target.read_text(encoding="utf-8")
    except GuardError:
        raise
    except OSError as exc:
        raise GuardError(f"cannot read required-text rule file {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise GuardError(f"required-text rule file is not UTF-8 text: {path}") from exc


def _rule_failure(
    rule: dict[str, Any],
    has_path: Callable[[str], bool],
    load_content: Callable[[str], str],
) -> str | None:
    if rule["kind"] == "required-paths":
        missing = [path for path in rule["paths"] if not has_path(path)]
        return f"Missing: {', '.join(missing)}" if missing else None
    if rule["kind"] == "one-of-path-sets":
        if any(all(map(has_path, paths)) for paths in rule["sets"]):
            return None
        alternatives = " or ".join(map(" + ".join, rule["sets"]))
        return f"Keep one complete set: {alternatives}"
    path = rule["path"]
    if not has_path(path):
        return f"File is missing: {path}"
    if rule["text"] not in load_content(path):
        return f"Required text is missing from {path}."
    return None


def check_rules(
    root: Path,
    config_path: Path,
    *,
    working_tree: bool = False,
) -> list[str]:
    rules = _load_rules(root, config_path, working_tree=working_tree)

    indexed = None if working_tree else _index_paths(root)

    def has_path(path: str) -> bool:
        if indexed is None:
            return (root / path).is_file()
        return indexed[path.encode()] == 1

    def load_content(path: str) -> str:
        return (_working_text if working_tree else _index_text)(root, path)

    issues: list[str] = []
    for rule in rules:
        failure = _rule_failure(rule, has_path, load_content)
        if failure:
            rule_id = rule["id"]
            message = rule.get("message", f"Commit guard rule {rule_id!r} failed.")
            issues.append(f"[{rule_id}] {message} {failure}")
    return issues


def _absolute_git_dir(root: Path) -> Path:
    result = subprocess.run(
        ["/usr/bin/git", "rev-parse", "--git-common-dir"],
        check=True,
        **_git_options(root),
    )
    return (root / result.stdout.decode().strip()).resolve()


def _effective_hooks_dir(root: Path) -> Path:
    result = subprocess.run(
        ["/usr/bin/git", "rev-parse", "--git-path", "hooks"],
        check=True,
        **_git_options(root),
    )
    return (root / result.stdout.decode().strip()).resolve()


def _check_external_hooks_delegate(root: Path, local_hooks: Path) -> None:
    effective = _effective_hooks_dir(root)
    if effective == local_hooks.resolve():
        return
    delegate = effective / HOOK_NAME
    if not delegate.is_file() or not os.access(delegate, os.X_OK):
        raise GuardError(
            f"core.hooksPath selects {effective}, so Git will not run {local_hooks / HOOK_NAME}. "
            f"Delegate to {local_hooks / HOOK_NAME}; no hook files were changed."
        )
    try:
        source = delegate.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise GuardError(
            f"cannot verify the configured commit-msg delegate {delegate}: {exc}",
        ) from exc
    if "--git-common-dir" not in source or "hooks/$name" not in source:
        raise GuardError(
            f"{delegate} does not appear to delegate to the repository's common hooks directory; "
            "installing would create an inactive guard, so no hook files were changed."
        )


def install(root: Path, config_path: Path) -> None:
    issues = check_rules(root, config_path, working_tree=True)
    if issues:
        raise GuardError("installation preflight failed:\n  " + "\n  ".join(issues))

    git_dir = _absolute_git_dir(root)
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    _check_external_hooks_delegate(root, hooks_dir)

    hook_path = hooks_dir / HOOK_NAME
    backup_path = hooks_dir / HOOK_BACKUP
    if hook_path.exists():
        try:
            current = hook_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise GuardError(
                f"cannot inspect existing hook {hook_path}: {exc}",
            ) from exc
        if HOOK_MARKER not in current:
            if backup_path.exists():
                raise GuardError(
                    f"cannot preserve {hook_path}: backup already exists at {backup_path}",
                )
            os.replace(hook_path, backup_path)

    script = f"""#!/bin/sh
# {HOOK_MARKER}
set -eu
root="$(git rev-parse --show-toplevel)"
common="$(git -C "$root" rev-parse --git-common-dir)"
case "$common" in
    /*) ;;
    *) common="$root/$common" ;;
esac
previous="$common/hooks/{HOOK_BACKUP}"
if [ -x "$previous" ]; then
    "$previous" "$@"
fi
# Linked worktrees share hooks, but older revisions may predate both files.
if [ ! -e "$root/tools/commit_guard.py" ] && [ ! -e "$root/{RULE_FILE}" ]; then
    tracked="$(git -C "$root" ls-tree --name-only HEAD -- tools/commit_guard.py {RULE_FILE})"
    staged="$(git -C "$root" ls-files -- tools/commit_guard.py {RULE_FILE})"
    if [ -z "$tracked$staged" ]; then
        exit 0
    fi
    echo "commit guard: restore tools/commit_guard.py and {RULE_FILE}" >&2
    exit 1
fi
exec python3 "$root/tools/commit_guard.py" --root "$root"
"""
    temporary = hooks_dir / f".{HOOK_NAME}.{os.getpid()}.tmp"
    temporary.write_text(script, encoding="utf-8")
    temporary.chmod(0o755)
    os.replace(temporary, hook_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"rules file (default: {RULE_FILE})",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="preflight and install the commit-msg hook",
    )
    args = parser.parse_args(argv)

    try:
        root = _repo_root(args.root)
        config_path = args.config or root / RULE_FILE
        if not config_path.is_absolute():
            config_path = root / config_path
        config_path = config_path.absolute()
        try:
            config_path.relative_to(root)
        except ValueError as exc:
            raise GuardError("the rule file must be inside the repository") from exc
        if args.install:
            install(root, config_path)
            print(f"installed {HOOK_NAME} commit guard for {root}")
            return 0
        issues = check_rules(root, config_path)
        if issues:
            print("Commit guard blocked this commit:", file=sys.stderr)
            for issue in issues:
                print(f"- {issue}", file=sys.stderr)
            return 1
        return 0
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        print(f"commit guard error: {detail or 'Git failed'}", file=sys.stderr)
        return 2
    except (GuardError, OSError) as exc:
        print(f"commit guard error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
