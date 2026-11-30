# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""limit.py <seconds> <command...>: run the command in its own process group; after <seconds>
send the whole group SIGTERM, then SIGKILL 30 s later, and exit 124 (as coreutils timeout
does). Otherwise exit with the command's code. Used by run.sh, which also runs where coreutils
timeout is missing (macOS)."""

import os
import signal
import subprocess
import sys


def main(argv: list[str]) -> int:
    seconds, command = float(argv[0]), argv[1:]
    proc = subprocess.Popen(command, start_new_session=True)
    try:
        return proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        print(f"limit.py: stopped after {seconds:.0f} s", file=sys.stderr)
        return 124


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
