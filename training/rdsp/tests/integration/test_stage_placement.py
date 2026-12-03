# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

"""Where a stage's GPUs land on a cluster of several nodes. The pipeline's stages are planned to
fill nodes in order, so that it crosses between nodes as few times as it can; a stage placed on
another node because its own looked busy for a moment makes every microbatch cross more often
(measured: 9B on two nodes, 3.5 s a step with one crossing, 4.3 s with three). A local Ray with
two 8-GPU nodes; no CUDA."""

import threading
import time

import pytest

ray = pytest.importorskip("ray")
from ray.cluster_utils import Cluster  # noqa: E402
from ray.util.placement_group import placement_group_table, remove_placement_group  # noqa: E402

from ray_deepspeed_pipeline.stage_group import place_stage  # noqa: E402


@pytest.fixture
def two_nodes():
    if ray.is_initialized():
        ray.shutdown()
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 32, "num_gpus": 8})
    cluster.add_node(num_cpus=32, num_gpus=8)
    ray.init(address=cluster.address, log_to_driver=False)
    nodes = sorted(
        (n["NodeID"] for n in ray.nodes() if n["Resources"].get("GPU")),
        key=lambda i: i != ray.get_runtime_context().get_node_id(),  # the driver's node first
    )
    yield nodes
    ray.shutdown()
    cluster.shutdown()


def node_of(pg):
    return next(iter(set(placement_group_table(pg)["bundles_to_node_id"].values())))


@ray.remote(num_gpus=8)
class Holder:
    def ready(self):
        return 1


def occupy(node):
    holder = Holder.options(
        scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
            node_id=node, soft=False
        )
    ).remote()
    ray.get(holder.ready.remote())
    return holder


def test_a_planned_stage_waits_for_its_own_machine(two_nodes):
    first, second = two_nodes
    holder = occupy(first)  # e.g. the calibration engine, still releasing its GPUs
    threading.Timer(4.0, lambda: ray.kill(holder)).start()
    start = time.monotonic()
    pg = place_stage(4, "STRICT_PACK", first, hard=True, timeout=60)
    assert node_of(pg) == first
    assert time.monotonic() - start > 2  # it waited for the GPUs, it did not move to `second`
    remove_placement_group(pg)


def test_a_planned_stage_falls_back_when_its_machine_stays_busy(two_nodes, monkeypatch):
    first, second = two_nodes
    monkeypatch.setattr("ray_deepspeed_pipeline.stage_group._HARD_PLACEMENT_S", 1.0)
    holder = occupy(first)  # kept: Ray stops an actor whose handle is gone
    pg = place_stage(4, "STRICT_PACK", first, hard=True, timeout=60)
    assert holder is not None
    assert node_of(pg) == second
    remove_placement_group(pg)


def test_a_preference_kept_from_a_rebuild_stays_soft(two_nodes):
    first, second = two_nodes
    holder = occupy(first)  # the stage's old machine, gone or busy
    start = time.monotonic()
    pg = place_stage(4, "STRICT_PACK", first, hard=False, timeout=60)
    assert holder is not None
    assert node_of(pg) == second
    assert time.monotonic() - start < 10
    remove_placement_group(pg)
