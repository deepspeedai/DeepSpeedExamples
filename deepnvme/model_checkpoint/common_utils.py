"""Helpers shared by the torch and safetensors examples: the DeepNVMe settings, the loading of the I/O ops, and the page
cache and verification helpers of the load scripts."""
import os

import torch
from deepspeed.ops.op_builder import AsyncIOBuilder, GDSBuilder

AIO_QUEUE_DEPTH = 8
AIO_BLOCK_SIZE = 8 * (1024**2)
AIO_INTRA_OP_PARALLEL = 1
AIO_SINGLE_SUBMIT = False
AIO_OVERLAP_EVENTS = False
PINNED_BUFFER_MB = 64


def load_io_ops(args):
    if AsyncIOBuilder().is_compatible():
        AsyncIOBuilder().load(verbose=False)
    if args.gpu and GDSBuilder().is_compatible():
        GDSBuilder().load(verbose=False)


def drop_page_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def verify(loaded, source, device):
    """Bit-exact comparison with the source state dict, 1 GiB at a time on the host."""
    assert loaded.keys() == source.keys()
    for name, src in source.items():
        got = loaded[name]
        assert got.dtype == src.dtype and got.shape == src.shape and got.stride() == src.stride(), name
        assert got.device == torch.device(device), name
        a, b = got.reshape(-1).view(torch.uint8), src.reshape(-1).view(torch.uint8)
        step = 1 << 30
        for i in range(0, a.numel(), step):
            if not torch.equal(a[i:i + step].cpu(), b[i:i + step]):
                raise AssertionError(f'{name} differs near byte {i}')
