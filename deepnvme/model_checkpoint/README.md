[FastPersist](https://arxiv.org/abs/2406.13768) is an optimization technique that leverages NVMe storage to accelerate model checkpointing. This folder contains micro-benchmarks and instructions for demonstrating FastPersist. 

## Enabling FastPersist Optimizations ##
FastPersist is provided by DeepSpeed's `FastFileWriter`. Calling `writer.save(obj, use_zipfile=True)` writes the same bytes as `torch.save(obj, file)`: the tensor data goes through a pinned bounce buffer to NVMe with DeepNVMe, in parallel, and no change to your torch installation is needed. This requires a DeepSpeed version that includes [`FastFileWriter.save`](https://github.com/deepspeedai/DeepSpeed/pull/9246) and torch 2.6.0 or later (for `torch.serialization.skip_data`).

`save()` falls back to `torch.save(obj, writer)`, with the writer as the file object, and is then not accelerated in parallel, when:
- the legacy (non-zipfile) format is used, so pass `--zipfile` to the scripts below to measure FastPersist,
- the I/O buffer is a GPU tensor (NVIDIA GDS), or
- torch does not support `skip_data`.

Earlier versions of this example required replacing `torch/serialization.py` in your torch installation with a patched copy (validated for torch 2.6.0). That is no longer needed, and the patched files have been removed. To use them with an older DeepSpeed, check out the version of this folder from before this change.

## Available Micro-benchmarks ##
This folder contains three different micro-benchmarks that are implemented by the following scripts:
1. torch_save_tensor.py: Serialize a raw pytorch tensor to disk using `FastFileWriter.save()`.
2. torch_save_model.py: Serialize a HF model to disk using `FastFileWriter.save()`. 
3. deepspeed_save_model.py: Serialize a HF model to disk using DeepSpeed integration (`ds_engine.save_checkpoint()` with the `fast` checkpoint writer). 

Each script provides a `--help` option to examine the available configurations. The scripts are written for single-process execution and so can be launched using `python`. 

As an example, the performance of checkpointing HF phi-3-mini model from GPU memory can be measured as follows: 
```
python torch_save_model.py --model phi3 --folder /mnt/nvme0 --gpu --zipfile
```

The script executes and reports the performance of the checkpointing workload using different mechanisms including vanilla `torch.save()`, FastPersist with CPU bounce buffer, FastPersist with NVIDIA GDS, etc. You can find the respective performance by searching the generated log for lines similar to the following snippet. For this example, the results below were collected on a node with eight local NVMe drives in RAID-0 (data-striped) on XFS, an H200 GPU, torch 2.9.1 and the default 64 MB I/O buffer. They show checkpointing throughputs of 1.03GB/sec and 10.76GB/sec for vanilla `torch.save()` (labelled test_save) and FastPersist with CPU bounce buffer (labelled test_ds_aio_fast_save) respectively. The checkpoint size depends on the model's data type and the transformers version.

```bash
test_save --  7.12 GB,  6.92 secs,  1.03 GB/s
test_ds_aio_fast_save --  7.12 GB,  0.66 secs, 10.76 GB/s
```
