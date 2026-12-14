# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Host-side settings of a stage worker. With one sequence or two per microbatch a worker's GPU
waits on the launching thread, so the host counts."""

import gc
import os

import torch


def parse_cpulist(text: str) -> set[int]:
    """The CPUs of a sysfs list, "0-3,8,10-11"."""
    cpus = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def gpu_cpus(root: str = "/sys/bus/pci/devices") -> set[int]:
    """The CPUs on the socket of this process's GPU; empty where sysfs does not say."""
    if not torch.cuda.is_available():
        return set()
    p = torch.cuda.get_device_properties(0)
    name = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    try:
        with open(os.path.join(root, name, "local_cpulist")) as f:
            return parse_cpulist(f.read())
    except OSError:
        return set()


def pin_to_gpu_socket() -> bool:
    """Run this process on its GPU's socket (RDSP_PIN_CPUS=0 switches it off). Threads started
    later inherit it. Returns whether it did."""
    if os.environ.get("RDSP_PIN_CPUS", "1") == "0" or not hasattr(os, "sched_setaffinity"):
        return False
    allowed = os.sched_getaffinity(0) & gpu_cpus()
    if not allowed:
        return False
    os.sched_setaffinity(0, allowed)
    return True


def freeze_heap() -> None:
    """Move everything alive now out of the garbage collector's sight. Once a worker is set up its
    objects live until it exits, and a full collection would walk them all, between two launches
    (RDSP_FREEZE_HEAP=0 switches it off)."""
    if os.environ.get("RDSP_FREEZE_HEAP", "1") != "0":
        gc.collect()
        gc.freeze()
