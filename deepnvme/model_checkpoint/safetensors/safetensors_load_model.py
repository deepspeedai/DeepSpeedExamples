"""safetensors counterpart of torch_load_model.py: load a HF model's state_dict with safetensors.torch.load_file() and
with DeepSpeed's FastSafeReader.load(), to GPU memory and to host memory, and compare the results.

The checkpoint is first written once with FastSafeWriter.save(). The file's page cache is dropped before every timed
load so that the reads come from the NVMe drives. load_file() to host memory maps the file and reads nothing, so every
timed load to host memory ends by reading one byte of each page of what it returned. Each loader runs once untimed on a
small file first, so that the timed loads include neither CUDA initialization nor the allocation of the reader's
buffers. Without a GPU, only the loads to host memory run.
"""
import argparse
import gc
import os
import statistics
import time
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from deepspeed.io import FastSafeReader, FastSafeWriter
import os as _os
import sys as _sys
_sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # save_model_utils.py, common_utils.py
from save_model_utils import get_model, HF_MODELS_DICT
from common_utils import drop_page_cache, verify, load_io_ops, AIO_BLOCK_SIZE, AIO_INTRA_OP_PARALLEL, AIO_QUEUE_DEPTH
from safetensors_utils import save_model_state_dict, touch_pages


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, type=str, help='Folder for the checkpoint file (an NVMe drive).')
    parser.add_argument('--model', required=True, type=str, help=f'HF model name. Supported: {list(HF_MODELS_DICT)}')
    parser.add_argument('--half', action='store_true', help='Convert the model to fp16 before saving.')
    parser.add_argument('--par', type=int, default=4, help='Number of parallel I/O threads of FastSafeReader.')
    parser.add_argument('--buffer_mb', type=int, default=512, help='MiB of pinned memory for FastSafeReader.')
    parser.add_argument('--single_buffer',
                        action='store_true',
                        help='Read into one window of the pinned memory, so reads and copies take turns, instead of '
                        'two halves that overlap them.')
    parser.add_argument('--direct_min_mb',
                        type=int,
                        default=16,
                        help='Host tensors of at least this many MiB are read straight into their memory instead of '
                        'through the pinned memory; 0 reads them all through it.')
    parser.add_argument('--trials',
                        type=int,
                        default=3,
                        help='Timed loads per loader and device; the median is shown.')
    parser.add_argument('--skip_load_file', action='store_true', help='Do not time vanilla safetensors load_file().')
    parser.add_argument('--skip_verify', action='store_true', help='Do not compare the loaded tensors to the source.')
    return parser.parse_args()


def load(name, path, device, reader):
    if name == 'load_file':
        tensors = load_file(path, device=device)
    else:
        tensors = reader.load(path, device=device)
    touch_pages(tensors)
    return tensors


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    print('Performance test of safetensors.torch.load_file() vs FastSafeReader.load()')
    print(f'torch version = {torch.__version__}')
    args = parse_arguments()
    if args.model not in HF_MODELS_DICT:
        print(f'Unknown model {args.model}, supported: {list(HF_MODELS_DICT)}')
        quit()
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.insert(0, 'cuda')
    else:
        print('No GPU: only the loads to host memory run.')
    path = os.path.join(args.folder, f'{args.model}_load_test.safetensors')
    warmup_path = os.path.join(args.folder, 'load_test_warmup.safetensors')
    for f in (path, warmup_path):
        if os.path.exists(f):
            print(f'{f} exists; remove it or choose another --folder.')
            quit()

    load_io_ops(SimpleNamespace(gpu=False))
    model, _, model_name, _ = get_model(args.model)
    if args.half:
        model = model.half()
    state_dict, metadata = save_model_state_dict(model)
    reader = None
    try:
        st = time.perf_counter()
        with FastSafeWriter(par=AIO_INTRA_OP_PARALLEL,
                            block_size=AIO_BLOCK_SIZE,
                            queue_depth=AIO_QUEUE_DEPTH,
                            window_bytes=64 << 20) as writer:
            writer.save(state_dict, path, metadata)
        write_sec = time.perf_counter() - st
        size_gib = os.path.getsize(path) / 1024**3
        print(f'Model name = {model_name}; checkpoint {size_gib:.2f} GiB written in {write_sec:.1f} secs')
        save_file({'w': torch.zeros(1 << 20, dtype=torch.uint8)}, warmup_path)

        reader = FastSafeReader(par=args.par,
                                window_bytes=args.buffer_mb << 20,
                                double_buffer=not args.single_buffer,
                                direct_min_bytes=args.direct_min_mb << 20)
        loaders = [] if args.skip_load_file else ['load_file']
        loaders.append('FastSafeReader.load')
        for name in loaders:
            for device in devices:
                load(name, warmup_path, device, reader)
                secs = []
                for _ in range(args.trials):
                    drop_page_cache(path)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    synchronize()
                    st = time.perf_counter()
                    loaded = load(name, path, device, reader)
                    synchronize()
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
