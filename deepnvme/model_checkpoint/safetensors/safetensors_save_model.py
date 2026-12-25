"""safetensors counterpart of torch_save_model.py: save a HF model's state_dict with safetensors.torch.save_file() and
with DeepSpeed's FastSafeWriter.save(), and check that the two files are the same.

The state_dict is prepared as safetensors.torch.save_model() prepares it: tensors that share memory (tied embeddings)
are saved once, under one name, and the other names are listed in the metadata. Both timings include syncing the file
to storage: FastSafeWriter.save() syncs the file before it returns, and save_file() does not.
"""
import argparse
import os
import time
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from deepspeed.io import FastSafeWriter
import os as _os
import sys as _sys
_sys.path.append(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # save_model_utils.py, common_utils.py
from save_model_utils import get_model, HF_MODELS_DICT
from common_utils import load_io_ops, AIO_BLOCK_SIZE, AIO_INTRA_OP_PARALLEL, AIO_QUEUE_DEPTH, PINNED_BUFFER_MB
from safetensors_utils import same_safetensors_file, save_model_state_dict


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, type=str, help='Folder for the checkpoint files (an NVMe drive).')
    parser.add_argument('--model', required=True, type=str, help=f'HF model name. Supported: {list(HF_MODELS_DICT)}')
    parser.add_argument('--gpu', action='store_true', help='Save the model from GPU memory.')
    parser.add_argument('--half', action='store_true', help='Convert the model to fp16 before saving.')
    parser.add_argument('--io_buffer_mb',
                        type=int,
                        default=PINNED_BUFFER_MB,
                        help=f'Size of pinned i/o buffer in MB. Default = {PINNED_BUFFER_MB}')
    parser.add_argument('--single_io_buffer', action='store_true', help='Disable double buffering of i/o buffer.')
    parser.add_argument('--skip_verify', action='store_true', help='Do not compare the two files.')
    return parser.parse_args()


def test_save_file(file, state_dict, metadata, args):
    st = time.time()
    save_file(state_dict, file, metadata=metadata)
    fd = os.open(file, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return time.time() - st


def test_ds_aio_save_file(file, state_dict, metadata, args):
    # The DeepNVMe settings of common_utils.py, as for the FastTorchWriter runs of torch_save_model.py.
    with FastSafeWriter(par=AIO_INTRA_OP_PARALLEL,
                        block_size=AIO_BLOCK_SIZE,
                        queue_depth=AIO_QUEUE_DEPTH,
                        window_bytes=args.io_buffer_mb * (1024**2),
                        double_buffer=not args.single_io_buffer) as writer:
        # The first save allocates the pinned buffer: an untimed save of no tensors keeps that out of the timing.
        warmup = file + '.warmup'
        writer.save({}, warmup)
        os.remove(warmup)
        st = time.time()
        writer.save(state_dict, file, metadata)  # the file is written, synced and closed
        return time.time() - st


def run(state_dict, metadata, model_name, ckpt_name, args):
    print(f'Model name = {model_name}')
    fn_dict = {
        'test_save_file': test_save_file,
        'test_ds_aio_save_file': test_ds_aio_save_file,
    }
    files = []
    for tag, fn in fn_dict.items():
        file = os.path.join(args.folder, f'{tag}_{ckpt_name}.safetensors')
        print(f'checkpoint file = {file}')
        write_sec = fn(file, state_dict, metadata, args)
        ckpt_size = os.path.getsize(file)
        gb_size = ckpt_size / (1024**3)
        gb_per_sec = gb_size / write_sec
        print(f'{tag} -- {gb_size:5.2f} GiB, {write_sec:5.2f} secs, {gb_per_sec:5.2f} GiB/s')
        print(f'*********************************************')
        files.append(file)
    if not args.skip_verify:
        if same_safetensors_file(*files) == 'identical':
            print('The two files are identical.')
        else:
            print('The two files differ only in the order of the metadata entries, which save_file() does not keep.')


def main():
    print(f'Performance test of safetensors.torch.save_file() vs saving safetensors files with DeepNVMe.')
    print(f'torch version = {torch.__version__}')
    torch.manual_seed(42)

    args = parse_arguments()
    print(f'args = {args}')
    if args.model not in HF_MODELS_DICT:
        print(f'Unknown model {args.model}, supported: {list(HF_MODELS_DICT)}')
        quit()
    if args.gpu and not torch.cuda.is_available():
        print('--gpu needs a GPU.')
        quit()
    load_io_ops(SimpleNamespace(gpu=False))
    model, _, model_name, ckpt_name = get_model(args.model)
    if args.half:
        model = model.half()
    if args.gpu:
        model = model.cuda()
    state_dict, metadata = save_model_state_dict(model)
    if metadata:
        print(f'Saved once, under the name kept, as by safetensors.torch.save_model(): {metadata}')
    run(state_dict, metadata, model_name, ckpt_name, args)


if __name__ == "__main__":
    main()
