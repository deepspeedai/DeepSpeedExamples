[FastPersist](https://arxiv.org/abs/2406.13768) is an optimization technique that leverages NVMe storage to accelerate model checkpointing. This folder contains micro-benchmarks and instructions for demonstrating FastPersist. 

## Enabling FastPersist Optimizations ##
FastPersist is provided by DeepSpeed's `FastTorchWriter`. Calling `writer.save(obj, path)` writes the same bytes as `torch.save(obj, file)`: the tensor data goes through a pinned bounce buffer to NVMe with DeepNVMe, in parallel, and no change to your torch installation is needed. This requires a DeepSpeed version that includes `FastTorchWriter` (built on [`FastFileWriter.save`](https://github.com/deepspeedai/DeepSpeed/pull/9246)), torch 2.6.0 or later (for `torch.serialization.skip_data`), Linux, and a file system that supports O_DIRECT.
```python
from deepspeed.io import FastTorchWriter
with FastTorchWriter(par=4, window_bytes=512 << 20) as writer:
    writer.save(model.state_dict(), 'model.pt')
```
There is no fallback to `torch.save()`: `save()` writes the zipfile format only, and raises, before it opens the file, for a torch that does not support `skip_data`, an object whose zip layout cannot be planned, and a pinned buffer that is not in host memory. The FastPersist run of the scripts below (`test_ds_aio_fast_save`) therefore needs `--zipfile`, and writes through a CPU pinned buffer; without the flag, `torch_save_model.py` and `torch_save_tensor.py` skip it with a message. `--gpu` only puts the tensors being saved on the GPU, and the run with the CPU buffer still uses `FastTorchWriter`. It also adds the NVIDIA GDS run (`test_ds_gds_fast_save`), whose buffer is in device memory and so cannot be used with `FastTorchWriter`: that run writes with `FastFileWriter`, whose `save()` takes the `torch.save(obj, writer)` path, with the writer as the file object, and is then not accelerated in parallel.

Earlier versions of this example required replacing `torch/serialization.py` in your torch installation with a patched copy (validated for torch 2.6.0). That is no longer needed, and the patched files have been removed. To use them with an older DeepSpeed, check out the version of this folder from before this change.

## Available Micro-benchmarks ##
This folder contains three different write micro-benchmarks (and a read one, and two for the safetensors format, described below) that are implemented by the following scripts:
1. torch_save_tensor.py: Serialize a raw pytorch tensor to disk using `FastTorchWriter.save()`.
2. torch_save_model.py: Serialize a HF model to disk using `FastTorchWriter.save()`.
3. deepspeed_save_model.py: Serialize a HF model to disk using DeepSpeed integration (`ds_engine.save_checkpoint()` with the `fast` checkpoint writer). 

Each script provides a `--help` option to examine the available configurations. The scripts are written for single-process execution and so can be launched using `python`. 

As an example, the performance of checkpointing HF phi-3-mini model from GPU memory can be measured as follows: 
```
python torch_save_model.py --model phi3 --folder /mnt/nvme0 --gpu --zipfile
```

The script executes and reports the performance of the checkpointing workload using different mechanisms including vanilla `torch.save()`, FastPersist with CPU bounce buffer, FastPersist with NVIDIA GDS, etc. You can find the respective performance by searching the generated log for lines similar to the following snippet. For this example, the results below were collected on a node with eight local NVMe drives in RAID-0 (data-striped) on XFS, an H200 GPU, torch 2.9.1 and the default 64 MiB I/O buffer. They show checkpointing throughputs of 1.03 GiB/s and 17.86 GiB/s for vanilla `torch.save()` (labelled test_save) and FastPersist with CPU bounce buffer (labelled test_ds_aio_fast_save, which uses `FastTorchWriter`) respectively. The drives of this node write about 30 GiB/s (`fio`, 4 jobs, 1 MiB direct writes); the write speed of the same drives varies between nodes, so compare numbers only within one node. The checkpoint size depends on the model's data type and the transformers version: the 7.12 GiB below is bf16 (transformers 5.27.1); transformers 4.57.6 loads phi3 in fp32 and gives 14.2 GiB.

```bash
test_save --  7.12 GiB,  6.93 secs,  1.03 GiB/s
test_ds_aio_fast_save --  7.12 GiB,  0.40 secs, 17.86 GiB/s
```

## Loading Checkpoints with FastTorchReader ##
The read side is provided by `FastTorchReader.load()`, which returns what `torch.load()` returns but reads the tensor bytes with DeepNVMe: O_DIRECT reads of a host tensor of at least 16 MiB go straight into the tensor's memory (`direct_min_bytes`, 0 turns it off), and all other tensors are read into a fixed pinned buffer and copied to host or GPU memory. The buffer (`window_bytes`, 512 MiB by default) is allocated on the first `load()`. With `double_buffer=True` (the default) it is split into two windows, so the next window is read while the previous one is copied; with `double_buffer=False`, reads and copies take turns. This is not GPUDirect Storage.
```python
from deepspeed.io import FastTorchReader
reader = FastTorchReader(par=4, window_bytes=512 << 20, double_buffer=True)
try:
    state_dict = reader.load('model.pt', map_location='cuda')
finally:
    reader.close()
```
It requires a DeepSpeed version that includes [`FastTorchReader.load`](https://github.com/deepspeedai/DeepSpeed/pull/9313), torch 2.9 or later, Linux, and a file system that supports O_DIRECT. `weights_only` defaults as in `torch.load()`. `map_location` can be `None`, a device string or a `torch.device`. There is no fallback to `torch.load()`: `load()` raises before reading anything for other `map_location` values, legacy-format files, files with the other byte order (big-endian or little-endian) than the machine's, and file systems without O_DIRECT.

`torch_load_model.py` measures it: it writes a HF model's state_dict with `FastTorchWriter.save()`, then loads it with `torch.load()` and with `FastTorchReader.load()`, to GPU and to host memory. Before timing, each loader loads a small file once, so that the timed loads include neither CUDA initialization nor the allocation of the pinned buffers. Each timed load starts with the file's page cache dropped, the median of `--trials` loads (default 3) is reported, and the first load of each loader and device is checked to be identical to the source. It needs a GPU with memory for the whole checkpoint, and host memory for about twice the checkpoint (the source state dict and a loaded copy).
```
python torch_load_model.py --model phi3 --folder /mnt/nvme0
```

## Models of tens of billions of parameters ##
`--model` also accepts dense and mixture-of-experts (MoE) models of tens of billions of parameters. Their bf16 checkpoints are 48 to 103 GiB, so they need a GPU with enough memory for the whole model (`--gpu`) and free space on the NVMe drive for the checkpoint files (`torch_save_model.py` leaves one file per mechanism it runs). Qwen4 needs a recent transformers release (5.27.1 was used) and has no usable tokenizer without `trust_remote_code`, so `torch_save_load_model.py` does not support it.

| `--model`         | type           | checkpoint | `torch.save` | FastPersist (CPU bounce buffer) | speedup |
| ----------------- | -------------- | ---------- | ------------ | ------------------------------- | ------- |
| `gemma4-26B-A4B`  | MoE, 4B active | 48.1 GiB   | 0.96 GiB/s   | 18.49 GiB/s                     | 19.3x   |
| `qwen3.8-27B`     | dense          | 50.1 GiB   | 0.96 GiB/s   | 19.02 GiB/s                     | 19.8x   |
| `gemma4-31B`      | dense          | 58.3 GiB   | 0.96 GiB/s   | 18.91 GiB/s                     | 19.7x   |
| `qwen3.6-35B-A3B` | MoE, 3B active | 64.6 GiB   | 0.93 GiB/s   | 18.56 GiB/s                     | 20.0x   |
| `qwen4-35B-A3B`   | MoE, 3B active | 103.4 GiB  | 0.92 GiB/s   | 18.90 GiB/s                     | 20.5x   |

These were measured on the same kind of node as above (`python torch_save_model.py --model <name> --folder /mnt/nvme0 --gpu --zipfile`, `torch.save` and the CPU bounce buffer only; `fio` wrote 30.8 GiB/s on the node at the time). FastPersist throughput stays between 18.5 and 19.0 GiB/s as the checkpoint grows from 48 to 103 GiB, below what the drives can write. The limit is the I/O settings of `torch_save_utils.py` (`AIO_INTRA_OP_PARALLEL = 1`, a 64 MiB buffer), not the CPU: on this node, saving 16 GiB of host tensors with `test_ds_aio_fast_save` gave 19.1 GiB/s with those settings, 25.0 with `AIO_INTRA_OP_PARALLEL = 4`, and 28.2 with 4 and `--io_buffer_mb 256` (medians of 6 runs in two jobs; `fio` wrote 19.6 to 29.8 GiB/s around those runs). The defaults are unchanged here. The `qwen4-35B-A3B` checkpoint is mostly one very large embedding table (20B n-gram embedding), so it is less typical of an MoE than the others. These runs used a local helper that runs only those two mechanisms; the output files were not compared with each other.

### Loading these checkpoints ###
`python torch_load_model.py --model <name> --folder /mnt/nvme0` on a node of the same type, measured separately from the saves above (default `--par 4 --buffer_mb 512 --trials 3`, double buffering). Throughputs are in GiB/s, medians of three loads.

| `--model`         | checkpoint | `torch.load` to GPU | `FastTorchReader.load` to GPU | `torch.load` to host | `FastTorchReader.load` to host |
| ----------------- | ---------- | ------------------- | ----------------------------- | -------------------- | ------------------------------ |
| `phi3`            | 7.1 GiB    | 1.48                | 27.4                          | 1.78                 | 31.0                           |
| `gemma4-26B-A4B`  | 48.1 GiB   | 1.40                | 31.2                          | 1.77                 | 32.8                           |
| `qwen3.8-27B`     | 50.1 GiB   | 1.40                | 28.0                          | 1.83                 | 33.8                           |
| `gemma4-31B`      | 58.3 GiB   | 1.39                | 31.0                          | 1.80                 | 34.2                           |
| `qwen3.6-35B-A3B` | 64.6 GiB   | 1.41                | 32.5                          | 1.84                 | 32.3                           |
| `qwen4-35B-A3B`   | 103.4 GiB  | 1.47                | 32.3                          | 1.87                 | 33.8                           |

The loaded tensors were identical to the source state dict in every case. `FastTorchReader.load()` is 18 to 23 times faster than `torch.load()` to the GPU and 17 to 19 times faster to host memory (`phi3` loads in 0.3 s, so its numbers vary more from run to run). The `FastTorchReader.load()` columns were measured with the [direct host reads](https://github.com/deepspeedai/DeepSpeed/pull/9313); the `torch.load()` columns are from an earlier run on the same node. GPUDirect Storage was not measured.

## safetensors Checkpoints ##
The [safetensors](https://github.com/huggingface/safetensors) format is saved and loaded with DeepNVMe by DeepSpeed's `FastSafeWriter` and `FastSafeReader`, the safetensors counterparts of `FastTorchWriter` and `FastTorchReader`, with the same constructor arguments:
- `FastSafeWriter(...).save(tensors, path, metadata=None)` writes the file that `safetensors.torch.save_file(tensors, path, metadata)` writes. It builds the header as safetensors does (tensors ordered by descending dtype alignment, then by name; the same dtype names and shapes; the JSON padded with spaces to a multiple of 8 bytes), and threads copy the header and the bytes of each tensor into the page-locked buffer, which is written to the file with O_DIRECT a window at a time (with double buffering, one window is written while the other is filled). GPU tensors are copied into the buffer a piece at a time, without a host copy of the whole tensor; the buffer made from the constructor's arguments is pinned by the accelerator when there is a GPU, so these copies run at full speed. The file is written, synced and closed when `save()` returns.
- `FastSafeReader(...).load(path, device='cpu')` returns what `safetensors.torch.load_file(path, device)` returns. It parses and checks the header, gives each tensor its own uninitialized storage on `device`, and reads them all with one `FastFileReader.batch()`: host tensors of at least `direct_min_bytes` (16 MiB by default) straight into their memory, and the others, and all GPU tensors, through the reader's page-locked windows (see `FastTorchReader` above).
```python
from deepspeed.io import FastSafeReader, FastSafeWriter
with FastSafeWriter(par=4, window_bytes=64 << 20) as writer:
    writer.save(model.state_dict(), 'model.safetensors')
with FastSafeReader(par=4, window_bytes=512 << 20) as reader:
    state_dict = reader.load('model.safetensors', device='cuda')
```
This needs a DeepSpeed version that includes `FastSafeWriter` and `FastSafeReader`, Linux, a file system that supports O_DIRECT, and a little-endian machine (safetensors files are little-endian, and these classes do not byteswap). DeepSpeed does not need the `safetensors` package for them; the scripts below do (0.7.0 was used), to compare with `save_file()` and `load_file()`.

There is no fallback to safetensors. `save()` raises, before it opens the file (an existing file is left as it is), what `save_file()` raises: `ValueError` for an object that is not a dict of tensors, and for sparse and non-contiguous tensors, and `RuntimeError` for tensors that share memory, such as tied embeddings. It also raises `ValueError` for a dtype that safetensors cannot store (`save_file()` raises `KeyError`) and for meta tensors, and `TypeError` for names or metadata that are not strings. The scripts below save tensors that share memory as `safetensors.torch.save_model()` does: `save_model_state_dict(model)` of `safetensors_utils.py` keeps the same one name of each group, drops the others, lists them in the metadata as `{dropped: kept}`, and makes every tensor contiguous. safetensors keeps the metadata in a hash map, so `save_file()` writes more than one metadata entry in an order that changes from call to call: with at most one entry, the two files are byte-identical; with more, they differ only in that order. `load()` raises `ValueError` for a header that safetensors rejects (too large, or offsets that do not cover the data exactly), for the dtypes that torch does not have (`F6_E2M3`, `F6_E3M2`) and for an `F4` tensor of odd last dimension, and `OSError` for a file system without O_DIRECT, all before anything is read. Unlike those of `load_file()` to host memory, which are views of one private mapping of the file, the tensors it returns do not share a storage, and host tensors of at least `direct_min_bytes` cannot be resized.

`safetensors_save_model.py` is the counterpart of `torch_save_model.py`: it saves a HF model's state dict with `save_file()` (labelled `test_save_file`) and with `FastSafeWriter.save()` (labelled `test_ds_aio_save_file`, with the DeepNVMe settings of `torch_save_utils.py` and its pinned buffer allocated before the timing), and checks that the two files are the same (`--skip_verify` skips that). Both timings include syncing the file to storage. The two files are left in `--folder`. `--gpu` saves the model from GPU memory, and the script stops without a GPU. `save_file()` converts every tensor to bytes in host memory before it writes the file, so it needs host memory for the whole checkpoint, also with `--gpu`.
```
python safetensors_save_model.py --model phi3 --folder /mnt/nvme0 --gpu
```
`safetensors_load_model.py` is the counterpart of `torch_load_model.py`, with the same conventions: it writes the state dict once with `FastSafeWriter.save()`, then times `load_file()` and `FastSafeReader.load()` to GPU and to host memory, with the page cache of the file dropped before each timed load, an untimed warm-up load of a small file for each loader and device, the median of `--trials` loads, and the first load of each loader and device checked to be identical to the source. `load_file()` to host memory maps the file and reads nothing, so each timed load to host memory, of either loader, ends by reading one byte of each page of the result, in order, with one thread (touching the pages from torch's intra-op threads defeats the kernel's readahead). `--direct_min_mb` sets `direct_min_bytes` (0 reads every tensor through the windows). Without a GPU, only the loads to host memory run.
```
python safetensors_load_model.py --model phi3 --folder /mnt/nvme0
```

The results below are to be measured on a GPU node of the type used above.

| `--model` | checkpoint | `save_file` | `FastSafeWriter.save` | speedup |
| --------- | ---------- | ----------- | --------------------- | ------- |
| `phi3`    | TBD        | TBD         | TBD                   | TBD     |

| `--model` | checkpoint | `load_file` to GPU | `FastSafeReader.load` to GPU | `load_file` to host | `FastSafeReader.load` to host |
| --------- | ---------- | ------------------ | ---------------------------- | ------------------- | ----------------------------- |
| `phi3`    | TBD        | TBD                | TBD                          | TBD                 | TBD                           |
