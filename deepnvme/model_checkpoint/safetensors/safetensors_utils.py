"""Helpers of the safetensors scripts; the files are saved and loaded by DeepSpeed's FastSafeWriter and FastSafeReader.

save_model_state_dict(model) prepares a state dict as safetensors.torch.save_model() does, same_safetensors_file()
compares two files, and touch_pages() reads into memory what a load to host memory returned. safetensors keeps the
metadata in a Rust HashMap, so save_file() writes several metadata entries in an order that changes from call to call;
FastSafeWriter writes them in the order of the dict, and the two files then differ only in that order.
"""
import json
import os
import struct

import torch
from safetensors.torch import _remove_duplicate_names


def save_model_state_dict(model):
    """(state_dict, metadata) that safetensors.torch.save_model(model, ...) passes to save_file: for each group of
    tensors that share memory, one name is kept (the same one) and the others are dropped and listed in the metadata
    as {dropped: kept}; every tensor is made contiguous. metadata is None if nothing was dropped."""
    state_dict = model.state_dict()
    metadata = None
    for kept_name, removed in _remove_duplicate_names(state_dict).items():
        for name in removed:
            if metadata is None:
                metadata = {}
            metadata.setdefault(name, kept_name)
            del state_dict[name]
    return {k: v.contiguous() for k, v in state_dict.items()}, metadata


def _data_start(path):
    """The file offset of the tensor data: the 8-byte header length and the header."""
    with open(path, 'rb') as f:
        n, = struct.unpack('<Q', f.read(8))
    return 8 + n


def same_safetensors_file(path_a, path_b, chunk_bytes=64 << 20):
    """'identical' if the two files are byte-identical, 'metadata order' if they differ only in the order of the
    metadata entries (which save_file does not keep), and raises AssertionError otherwise."""
    start_a, start_b = _data_start(path_a), _data_start(path_b)
    if start_a != start_b or os.path.getsize(path_a) != os.path.getsize(path_b):
        raise AssertionError(f'{path_a} and {path_b} have headers or data of different sizes')
    with open(path_a, 'rb') as a, open(path_b, 'rb') as b:
        head_a, head_b = a.read(start_a), b.read(start_b)
        while True:
            x, y = a.read(chunk_bytes), b.read(chunk_bytes)
            if x != y:
                raise AssertionError(f'the tensor data of {path_a} and {path_b} differ')
            if not x:
                break
    if head_a == head_b:
        return 'identical'
    if json.loads(head_a[8:]) != json.loads(head_b[8:]):
        raise AssertionError(f'the headers of {path_a} and {path_b} differ')
    return 'metadata order'


def touch_pages(tensors):
    """Reads one byte of every page of the host storages of tensors, in order. safetensors.torch.load_file to the host
    maps the file and reads nothing; this reads what the load returned into memory."""
    seen = set()
    for t in tensors.values():
        s = t.untyped_storage()
        if t.device.type != 'cpu' or not s.nbytes() or s.data_ptr() in seen:
            continue
        seen.add(s.data_ptr())
        # One thread: faults from torch's intra-op threads land all over the mapping and defeat the kernel's
        # readahead (50 times slower for a 1 GiB file).
        torch.empty(0, dtype=torch.uint8).set_(s).numpy()[::4096].sum()
