# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import gc

from ray_deepspeed_pipeline import worker_host


def test_parse_cpulist():
    assert worker_host.parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert worker_host.parse_cpulist("") == set()


def test_nothing_is_pinned_without_a_gpu_socket(monkeypatch):
    monkeypatch.setattr(worker_host, "gpu_cpus", lambda: set())
    assert not worker_host.pin_to_gpu_socket()
    monkeypatch.setenv("RDSP_PIN_CPUS", "0")
    assert not worker_host.pin_to_gpu_socket()


def test_gpu_cpus_reads_the_gpus_sysfs_entry(monkeypatch, tmp_path):
    class Properties:
        pci_domain_id, pci_bus_id, pci_device_id = 0, 0x53, 0

    monkeypatch.setattr(worker_host.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(worker_host.torch.cuda, "get_device_properties", lambda i: Properties)
    (tmp_path / "0000:53:00.0").mkdir()
    (tmp_path / "0000:53:00.0" / "local_cpulist").write_text("0-47,96-143\n")
    assert worker_host.gpu_cpus(str(tmp_path)) == set(range(48)) | set(range(96, 144))
    assert worker_host.gpu_cpus(str(tmp_path / "none")) == set()


def test_freeze_heap_freezes_and_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("RDSP_FREEZE_HEAP", "0")
    before = gc.get_freeze_count()
    worker_host.freeze_heap()
    assert gc.get_freeze_count() == before
    monkeypatch.delenv("RDSP_FREEZE_HEAP")
    try:
        worker_host.freeze_heap()
        assert gc.get_freeze_count() > before
    finally:
        gc.unfreeze()
