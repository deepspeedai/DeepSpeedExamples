"""Read counterpart of torch_save_model.py: load a HF model's state_dict with torch.load() and with
FastTorchReader.load(), to GPU memory and to host memory, and compare the results.

The checkpoint is first written once with FastTorchWriter.save(). The file's page cache is dropped before every
timed load so that the reads come from the NVMe drives. Each loader runs once untimed on a small file first, so that
the timed loads include neither CUDA initialization nor the allocation of FastTorchReader's pinned buffers.
"""
import argparse
import gc
import os
import statistics
import time
from types import SimpleNamespace

import torch

from save_model_utils import get_model, HF_MODELS_DICT
from torch_save_utils import load_io_ops, _test_ds_fast_save
from deepspeed.io import FastTorchReader


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, type=str, help='Folder for the checkpoint file (an NVMe drive).')
    parser.add_argument('--model', required=True, type=str, help=f'HF model name. Supported: {list(HF_MODELS_DICT)}')
    parser.add_argument('--half', action='store_true', help='Convert the model to fp16 before saving.')
    parser.add_argument('--par', type=int, default=4, help='Number of parallel I/O threads of FastTorchReader.')
    parser.add_argument('--buffer_mb', type=int, default=512, help='MiB of pinned memory for FastTorchReader.load.')
    parser.add_argument('--single_buffer',
                        action='store_true',
                        help='Read into one window of the pinned memory, so reads and copies take turns, instead of '
                        'two halves that overlap them.')
    parser.add_argument('--trials', type=int, default=3, help='Timed loads per loader and device; the median is shown.')
    parser.add_argument('--skip_torch_load', action='store_true', help='Do not time vanilla torch.load().')
    parser.add_argument('--skip_verify', action='store_true', help='Do not compare the loaded tensors to the source.')
    return parser.parse_args()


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


def load(name, path, device, reader):
    if name == 'torch.load':
        return torch.load(path, map_location=device, weights_only=True)
    return reader.load(path, map_location=device, weights_only=True)


def main():
    print('Performance test of torch.load() vs FastTorchReader.load()')
    print(f'torch version = {torch.__version__}')
    args = parse_arguments()
    if args.model not in HF_MODELS_DICT:
        print(f'Unknown model {args.model}, supported: {list(HF_MODELS_DICT)}')
        quit()
    if not torch.cuda.is_available():
        print('This benchmark needs a GPU.')
        quit()
    path = os.path.join(args.folder, f'{args.model}_load_test.pt')
    warmup_path = os.path.join(args.folder, 'load_test_warmup.pt')
    for f in (path, warmup_path):
        if os.path.exists(f):
            print(f'{f} exists; remove it or choose another --folder.')
            quit()

    load_io_ops(SimpleNamespace(gpu=False))
    model, _, model_name, _ = get_model(args.model)
    if args.half:
        model = model.half()
    state_dict = model.state_dict()
    write_args = SimpleNamespace(zipfile=True, io_buffer_mb=64, single_io_buffer=False, no_statistics=True, gpu=False)
    reader = None
    try:
        write_sec = _test_ds_fast_save(path, state_dict, write_args, False)
        size_gib = os.path.getsize(path) / 1024**3
        print(f'Model name = {model_name}; checkpoint {size_gib:.2f} GiB written in {write_sec:.1f} secs')
        torch.save({'w': torch.zeros(1 << 20, dtype=torch.uint8)}, warmup_path)

        reader = FastTorchReader(par=args.par,
                                 window_bytes=args.buffer_mb << 20,
                                 double_buffer=not args.single_buffer)
        loaders = [] if args.skip_torch_load else ['torch.load']
        loaders.append('FastTorchReader.load')
        for name in loaders:
            for device in ['cuda', 'cpu']:
                load(name, warmup_path, device, reader)
                secs = []
                for _ in range(args.trials):
                    drop_page_cache(path)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    st = time.perf_counter()
                    loaded = load(name, path, device, reader)
                    torch.cuda.synchronize()
                    secs.append(time.perf_counter() - st)
                    if not args.skip_verify and len(secs) == 1:
                        verify(loaded, state_dict, 'cuda:0' if device == 'cuda' else device)
                    del loaded
                sec = statistics.median(secs)
                runs = ', '.join(f'{s:.2f}' for s in secs)
                print(f'{name} -> {device}: {size_gib:6.2f} GiB, {sec:6.2f} secs, {size_gib / sec:6.2f} GiB/s '
                      f'(median of {len(secs)}: {runs} secs)')
        if not args.skip_verify:
            print('Every first load of each loader and device was identical to the source state dict.')
    finally:
        if reader is not None:
            reader.close()
        for f in (path, warmup_path):
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    main()
