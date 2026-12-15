[FastPersist](https://arxiv.org/abs/2406.13768) is an optimization technique that leverages NVMe storage to accelerate model checkpointing. This folder contains micro-benchmarks and instructions for demonstrating FastPersist. 

## Enabling FastPersist Optimizations ##
FastPersist is provided by DeepSpeed's `FastFileWriter`. Calling `writer.save(obj, use_zipfile=True)` writes the same bytes as `torch.save(obj, file)`: the tensor data goes through a pinned bounce buffer to NVMe with DeepNVMe, in parallel, and no change to your torch installation is needed. This requires a DeepSpeed version that includes [`FastFileWriter.save`](https://github.com/deepspeedai/DeepSpeed/pull/9246) and torch 2.6.0 or later (for `torch.serialization.skip_data`).

`save()` falls back to `torch.save(obj, writer)`, with the writer as the file object, and is then not accelerated in parallel, when:
- the legacy (non-zipfile) format is used, so pass `--zipfile` to the scripts below to measure FastPersist,
- the I/O buffer is a GPU tensor (NVIDIA GDS), or
- torch does not support `skip_data`.

Earlier versions of this example required replacing `torch/serialization.py` in your torch installation with a patched copy (validated for torch 2.6.0). That is no longer needed, and the patched files have been removed. To use them with an older DeepSpeed, check out the version of this folder from before this change.

## Available Micro-benchmarks ##
This folder contains three different write micro-benchmarks (and a read one, described below) that are implemented by the following scripts:
1. torch_save_tensor.py: Serialize a raw pytorch tensor to disk using `FastFileWriter.save()`.
2. torch_save_model.py: Serialize a HF model to disk using `FastFileWriter.save()`. 
3. deepspeed_save_model.py: Serialize a HF model to disk using DeepSpeed integration (`ds_engine.save_checkpoint()` with the `fast` checkpoint writer). 

Each script provides a `--help` option to examine the available configurations. The scripts are written for single-process execution and so can be launched using `python`. 

As an example, the performance of checkpointing HF phi-3-mini model from GPU memory can be measured as follows: 
```
python torch_save_model.py --model phi3 --folder /mnt/nvme0 --gpu --zipfile
```

The script executes and reports the performance of the checkpointing workload using different mechanisms including vanilla `torch.save()`, FastPersist with CPU bounce buffer, FastPersist with NVIDIA GDS, etc. You can find the respective performance by searching the generated log for lines similar to the following snippet. For this example, the results below were collected on a node with eight local NVMe drives in RAID-0 (data-striped) on XFS, an H200 GPU, torch 2.9.1 and the default 64 MiB I/O buffer. They show checkpointing throughputs of 1.03 GiB/s and 10.76 GiB/s for vanilla `torch.save()` (labelled test_save) and FastPersist with CPU bounce buffer (labelled test_ds_aio_fast_save) respectively. The checkpoint size depends on the model's data type and the transformers version.

```bash
test_save --  7.12 GiB,  6.92 secs,  1.03 GiB/s
test_ds_aio_fast_save --  7.12 GiB,  0.66 secs, 10.76 GiB/s
```

## Loading Checkpoints with FastFileReader ##
The read side is provided by `FastFileReader.load()`, which returns what `torch.load()` returns but reads the tensor bytes with DeepNVMe: O_DIRECT reads into a pinned bounce buffer, then a copy to host or GPU memory, overlapped with the next read. This is not GPUDirect Storage.
```python
from deepspeed.io import FastFileReader
reader = FastFileReader(par=4)
try:
    state_dict = reader.load('model.pt', map_location='cuda')
finally:
    reader.close()
```
It requires a DeepSpeed version that includes [`FastFileReader.load`](https://github.com/deepspeedai/DeepSpeed/pull/9313), torch 2.9 or later, Linux, and a file system that supports O_DIRECT. `weights_only` defaults as in `torch.load()`. `map_location` can be `None`, a device string or a `torch.device`. `torch.load()` itself loads the checkpoint for other `map_location` values, legacy-format files, files written on a machine of the other byte order, and file systems without O_DIRECT.

`torch_load_model.py` measures it: it writes a HF model's state_dict with `FastFileWriter.save()`, then loads it with `torch.load()` and with `FastFileReader.load()`, to GPU and to host memory. Before timing, each loader loads a small file once, so that the timed loads include neither CUDA initialization nor the allocation of the pinned buffers. Each timed load starts with the file's page cache dropped, the median of `--trials` loads (default 3) is reported, and the first load of each loader and device is checked to be identical to the source. The script stops if `FastFileReader.load()` falls back to `torch.load()`. It needs a GPU with memory for the whole checkpoint, and host memory for about twice the checkpoint (the source state dict and a loaded copy).
```
python torch_load_model.py --model phi3 --folder /mnt/nvme0
```

## Models of tens of billions of parameters ##
`--model` also accepts dense and mixture-of-experts (MoE) models of tens of billions of parameters. Their bf16 checkpoints are 48 to 103 GiB, so they need a GPU with enough memory for the whole model (`--gpu`) and free space on the NVMe drive for the checkpoint files (`torch_save_model.py` leaves one file per mechanism it runs). Qwen4 needs a recent transformers release (5.27.1 was used) and has no usable tokenizer without `trust_remote_code`, so `torch_save_load_model.py` does not support it.

| `--model` | type | checkpoint | `torch.save` | FastPersist (CPU bounce buffer) | speedup |
|---|---|---|---|---|---|
| `gemma4-26B-A4B` | MoE, 4B active | 48.1 GiB | 0.96 GiB/s | 10.68 GiB/s | 11.1x |
| `qwen3.8-27B` | dense | 50.1 GiB | 0.95 GiB/s | 10.69 GiB/s | 11.3x |
| `gemma4-31B` | dense | 58.3 GiB | 0.96 GiB/s | 11.26 GiB/s | 11.7x |
| `qwen3.6-35B-A3B` | MoE, 3B active | 64.6 GiB | 0.93 GiB/s | 11.61 GiB/s | 12.5x |
| `qwen4-35B-A3B` | MoE, 3B active | 103.4 GiB | 0.91 GiB/s | 11.05 GiB/s | 12.1x |

These were measured on the same node as above (`python torch_save_model.py --model <name> --folder /mnt/nvme0 --gpu --zipfile`, `torch.save` and the CPU bounce buffer only). FastPersist throughput stays between 10.7 and 11.6 GiB/s as the checkpoint grows from 48 to 103 GiB. The `qwen4-35B-A3B` checkpoint is mostly one very large embedding table (20B n-gram embedding), so it is less typical of an MoE than the others. These runs used a local helper that runs only those two mechanisms; the output files were not compared with each other.

### Loading these checkpoints ###
`python torch_load_model.py --model <name> --folder /mnt/nvme0` on the same node (default `--par 4 --window_mb 256 --trials 3`). Throughputs are in GiB/s, medians of three loads.

| `--model` | checkpoint | `torch.load` to GPU | `FastFileReader.load` to GPU | `torch.load` to host | `FastFileReader.load` to host |
|---|---|---|---|---|---|
| `phi3` | 7.1 GiB | 1.46 | 27.5 | 1.78 | 22.9 |
| `gemma4-26B-A4B` | 48.1 GiB | 1.27 | 25.7 | 1.77 | 19.2 |
| `qwen3.8-27B` | 50.1 GiB | 1.25 | 28.0 | 1.82 | 21.6 |
| `gemma4-31B` | 58.3 GiB | 1.23 | 28.3 | 1.79 | 20.3 |
| `qwen3.6-35B-A3B` | 64.6 GiB | 1.27 | 28.7 | 1.84 | 19.4 |
| `qwen4-35B-A3B` | 103.4 GiB | 1.45 | 27.6 | 1.85 | 20.7 |

The loaded tensors were identical to the source state dict in every case. `FastFileReader.load()` is 15 to 23 times faster than `torch.load()` to the GPU and 11 to 13 times faster to host memory. GPUDirect Storage was not measured.
