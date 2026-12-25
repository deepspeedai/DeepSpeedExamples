[FastPersist](https://arxiv.org/abs/2406.13768) is an optimization technique that leverages NVMe storage to accelerate model checkpointing. This folder contains micro-benchmarks and instructions for demonstrating it with DeepSpeed's DeepNVMe-based checkpoint readers and writers, for two checkpoint formats:

| Folder | Format | Writer | Reader |
| ------ | ------ | ------ | ------ |
| [`torch/`](torch/README.md) | `torch.save()` zipfile (`.pt`) | `FastTorchWriter` | `FastTorchReader` |
| [`safetensors/`](safetensors/README.md) | [safetensors](https://github.com/huggingface/safetensors) (`.safetensors`) | `FastSafeWriter` | `FastSafeReader` |

Each folder has its own README with the scripts, usage, and results. The scripts are launched from their own folder, for example:
```
cd torch && python torch_save_model.py --model phi3 --folder /mnt/nvme0 --gpu --zipfile
cd safetensors && python safetensors_save_model.py --model phi3 --folder /mnt/nvme0 --gpu
```

The two sets of scripts share the following files in this folder:
- `save_model_utils.py`: the HF models that are supported (`--model`), and the command-line arguments of the save scripts.
- `common_utils.py`: the DeepNVMe settings (I/O queue depth, block size, parallelism, pinned buffer size), the loading of the I/O ops, and the page-cache and verification helpers of the load scripts.
- `requirements.txt`: `pip install -r requirements.txt` (the safetensors package is also needed by the torch scripts, to compare formats).
