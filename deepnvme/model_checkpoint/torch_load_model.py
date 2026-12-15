"""Read counterpart of torch_save_model.py: load a HF model's state_dict with torch.load() and with
FastFileReader.load(), to GPU memory and to host memory, and compare the results.

The checkpoint is first written once with FastFileWriter.save(). The file's page cache is dropped before every
load so that the reads come from the NVMe drives.
"""
import argparse
import gc
import os
import time
from types import SimpleNamespace

import torch

from save_model_utils import get_model, HF_MODELS_DICT
from torch_save_utils import load_io_ops, _test_ds_fast_save
from deepspeed.io import FastFileReader


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, type=str, help='Folder for the checkpoint file (an NVMe drive).')
    parser.add_argument('--model', required=True, type=str, help=f'HF model name. Supported: {list(HF_MODELS_DICT)}')
    parser.add_argument('--half', action='store_true', help='Convert the model to fp16 before saving.')
    parser.add_argument('--par', type=int, default=4, help='Number of parallel I/O threads of FastFileReader.')
    parser.add_argument('--window_mb',
                        type=int,
                        default=256,
                        help='Size in MB of the pinned read windows (the I/O buffer is two windows).')
    parser.add_argument('--skip_torch_load', action='store_true', help='Do not time vanilla torch.load().')
    parser.add_argument('--skip_verify', action='store_true', help='Do not compare the loaded tensors to the source.')
    return parser.parse_args()


def drop_page_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def verify(loaded, source, device):
    """Bit-exact comparison with the source state dict, 1 GiB at a time."""
    assert loaded.keys() == source.keys()
    for name, src in source.items():
        got = loaded[name]
        assert got.dtype == src.dtype and got.shape == src.shape and got.device.type == device, name
        a, b = got.reshape(-1).view(torch.uint8), src.reshape(-1).view(torch.uint8)
        step = 1 << 30
        for i in range(0, a.numel(), step):
            if not torch.equal(a[i:i + step], b[i:i + step].to(a.device)):
                raise AssertionError(f'{name} differs near byte {i}')


def main():
    print('Performance test of torch.load() vs FastFileReader.load()')
    print(f'torch version = {torch.__version__}')
    args = parse_arguments()
    if args.model not in HF_MODELS_DICT:
        print(f'Unknown model {args.model}, supported: {list(HF_MODELS_DICT)}')
        quit()
    if not torch.cuda.is_available():
        print('This benchmark needs a GPU.')
        quit()

    load_io_ops(SimpleNamespace(gpu=False))
    model, _, model_name, ckpt_name = get_model(args.model)
    if args.half:
        model = model.half()
    state_dict = model.state_dict()
    path = os.path.join(args.folder, f'{ckpt_name}.pt')
    write_args = SimpleNamespace(zipfile=True,
                                 io_buffer_mb=64,
                                 single_io_buffer=False,
                                 no_statistics=True,
                                 gpu=False)
    write_sec = _test_ds_fast_save(path, state_dict, write_args, False)
    size_gib = os.path.getsize(path) / 1024**3
    print(f'Model name = {model_name}; checkpoint {size_gib:.2f} GiB written in {write_sec:.1f} s')

    reader = FastFileReader(par=args.par)
    runs = [] if args.skip_torch_load else [('torch.load', 'cuda'), ('torch.load', 'cpu')]
    runs += [('FastFileReader.load', 'cuda'), ('FastFileReader.load', 'cpu')]
    try:
        for name, device in runs:
            drop_page_cache(path)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            st = time.time()
            if name == 'torch.load':
                loaded = torch.load(path, map_location=device, weights_only=True)
            else:
                loaded = reader.load(path, map_location=device, window_bytes=args.window_mb << 20)
            torch.cuda.synchronize()
            sec = time.time() - st
            print(f'{name} -> {device}: {size_gib:6.2f} GiB, {sec:6.2f} secs, {size_gib / sec:6.2f} GiB/s')
            if not args.skip_verify:
                verify(loaded, state_dict, device)
                print('  loaded tensors are identical to the source state dict')
            del loaded
    finally:
        os.remove(path)


if __name__ == "__main__":
    main()
