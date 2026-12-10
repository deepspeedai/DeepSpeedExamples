# Runs the AP eval harness with the tiled-remat token budget overridden (the harness has no budget flag).
# Usage: python eval_budget_wrapper.py <budget> <eval args...>
#
# Also widens the harness's worker-rebuild retry, for our wall searches only. After an out-of-memory probe the harness
# kills the worker and rebuilds it on the same GPU, retrying while the old actor still holds GPU memory, but only for
# OutOfMemoryError. A new worker can fail earlier, creating its CUDA context in set_device, with a CUDA AcceleratorError
# ("CUDA error: out of memory"); that aborted the Qwen3.5-27B gc and offload searches. During a rebuild that error is
# retried too. Probe failures keep the harness's own class-only rule.
# Also applies an optional per-GPU host budget (see EVAL_HOST_BUDGET_GIB below).
import sys

budget = int(sys.argv.pop(1))
import arctic_platform.sft.eval.arms as arms
import arctic_platform.sft.eval.__main__ as harness

arms.TILED_REMAT_TOKEN_BUDGET = budget
print(f"EVAL_BUDGET_OVERRIDE={budget}", flush=True)


def cuda_context_oom(exc):
    """A CUDA AcceleratorError reporting out of memory, directly or through Ray's cause or ``raise ... from``."""
    pending, seen = [exc], set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        if any(cls.__name__ == "AcceleratorError" for cls in type(error).__mro__) and "out of memory" in str(error):
            return True
        pending.extend([error.__cause__, getattr(error, "cause", None)])
    return False


_restart_worker = harness._restart_worker


def restart_worker(holder, model_name, arm):
    strict = harness._is_oom
    harness._is_oom = lambda exc: strict(exc) or cuda_context_oom(exc)  # read by _restart_worker's retry check
    try:
        return _restart_worker(holder, model_name, arm)
    finally:
        harness._is_oom = strict


harness._restart_worker = restart_worker

# Optional per-GPU host budget for offloaded activations (EVAL_HOST_BUDGET_GIB), for walls under a realistic node's host
# share. A probe that otherwise passed fails with "host_over_budget" when its activation host use, the worker's RSS minus
# the same model's gc RSS (EVAL_HOST_BASELINE_GIB: optimizer state, gradients, base), exceeds the budget. That models
# today's all-or-nothing offload engine under the cap. The failure rebuilds the worker, so the next probe starts with a
# fresh pinned pool (the pool never shrinks within a worker).
import os

HOST_BUDGET_GIB = float(os.environ["EVAL_HOST_BUDGET_GIB"]) if os.environ.get("EVAL_HOST_BUDGET_GIB") else None
HOST_BASELINE_GIB = float(os.environ.get("EVAL_HOST_BASELINE_GIB", "0"))
_probe_failure = harness._probe_failure


def probe_failure(failure, losses, stats, max_peak_gib):
    result = _probe_failure(failure, losses, stats, max_peak_gib)
    if result is None and HOST_BUDGET_GIB is not None and stats is not None:
        activation_host = stats["host_rss_gib"] - HOST_BASELINE_GIB
        print(f"host_budget activation_host_gib={activation_host:.1f} budget_gib={HOST_BUDGET_GIB:.1f}", flush=True)
        if activation_host > HOST_BUDGET_GIB:
            return "host_over_budget"
    return result


harness._probe_failure = probe_failure
if HOST_BUDGET_GIB is not None:
    print(f"EVAL_HOST_BUDGET_GIB={HOST_BUDGET_GIB} EVAL_HOST_BASELINE_GIB={HOST_BASELINE_GIB}", flush=True)
if __name__ == "__main__":
    harness.main()
