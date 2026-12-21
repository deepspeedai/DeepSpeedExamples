# Runs the AP eval harness with the tiled-remat token budget overridden (the harness has no budget flag).
# Usage: python eval_budget_wrapper.py <budget> <eval args...>
#
# Also widens the harness's worker-rebuild retry, for our wall searches only. After an out-of-memory probe the harness
# kills the worker and rebuilds it on the same GPU, retrying while the old actor still holds GPU memory, but only for
# OutOfMemoryError. A new worker can fail earlier, creating its CUDA context in set_device, with a CUDA AcceleratorError
# ("CUDA error: out of memory"); that aborted the Qwen3.5-27B ac and offload searches. During a rebuild that error is
# retried too. Probe failures keep the harness's own class-only rule.
import os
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

# Tiled loss (EVAL_LOSS=tiled; common.sh sets it for Olmo Hybrid and Granite), for models liger cannot fuse the
# cross-entropy for: Granite refuses it, Olmo Hybrid has no liger patcher and would build full-vocabulary logits. Sends
# the batch through AP's sft_ce loss with logits_optimization=memory (hidden states tiled through the LM head, replayed
# in backward); the model keeps whatever liger kernels apply to it. Needs AP branch tjruwase/sft-ce-last-hidden.
if os.environ.get("EVAL_LOSS") == "tiled":
    _pack = harness.pack_exact_length

    def pack_tiled_loss(*args, **kwargs):
        batch = _pack(*args, **kwargs)
        batch["processing"] = {"loss_fn": "sft_ce", "config": {"logits_optimization": "memory"}}
        return batch

    harness.pack_exact_length = pack_tiled_loss
    print("EVAL_LOSS=tiled: loss_fn=sft_ce, logits_optimization=memory (liger kernels unchanged)", flush=True)

if __name__ == "__main__":
    harness.main()
