# Checks the wrapper's rebuild-retry widening against the unmodified AP harness, with fake errors (no GPU or Ray actors).
import os
import sys

sys.argv = ["eval_budget_wrapper.py", "8192"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_budget_wrapper as w

harness = w.harness


class AcceleratorError(RuntimeError):
    pass


class OutOfMemoryError(RuntimeError):
    pass


class RayTaskErrorLike(Exception):
    def __init__(self, cause):
        super().__init__(str(cause))
        self.cause = cause


assert w.cuda_context_oom(RayTaskErrorLike(AcceleratorError("CUDA error: out of memory")))
assert not w.cuda_context_oom(AcceleratorError("CUDA error: an illegal memory access was encountered"))
assert not w.cuda_context_oom(RuntimeError("CUDA error: out of memory"))

calls = []
errors = [RayTaskErrorLike(AcceleratorError("CUDA error: out of memory")), None]


def fake_build(model_name, arm):
    calls.append(1)
    e = errors.pop(0)
    if e is not None:
        raise e
    return "new-worker"


class FakeWorker:
    class destroy:
        @staticmethod
        def remote():
            return None


harness._build_worker = fake_build
harness._REBUILD_WAIT_S = 0
harness.ray.get = lambda x: None
harness.ray.kill = lambda x: None
holder = {"worker": FakeWorker()}
harness._restart_worker(holder, "m", "gc")
assert holder["worker"] == "new-worker" and len(calls) == 2, calls
assert not harness._is_oom(RayTaskErrorLike(AcceleratorError("CUDA error: out of memory")))  # restored after rebuild

errors[:] = [AcceleratorError("CUDA error: an illegal memory access was encountered")]
try:
    harness._restart_worker({"worker": FakeWorker()}, "m", "gc")
    raise SystemExit("expected the illegal-access error to propagate")
except AcceleratorError:
    pass
print("WRAPPER_RETRY_OK")
