# FastPersist for safetensors Checkpoints #
Run the scripts from this folder (they import `common_utils.py` and `save_model_utils.py` from the parent folder).

The [safetensors](https://github.com/huggingface/safetensors) format is saved and loaded with DeepNVMe by DeepSpeed's `FastSafeWriter` and `FastSafeReader`, the safetensors counterparts of `FastTorchWriter` and `FastTorchReader` (see the [torch README](../torch/README.md)), with the same constructor arguments:
- `FastSafeWriter(...).save(tensors, path, metadata=None)` writes the file that `safetensors.torch.save_file(tensors, path, metadata)` writes. It builds the header as safetensors does (tensors ordered by descending dtype alignment, then by name; the same dtype names and shapes; the JSON padded with spaces to a multiple of 8 bytes), and threads copy the header and the bytes of each tensor into the page-locked buffer, which is written to the file with O_DIRECT a window at a time (with double buffering, one window is written while the other is filled). GPU tensors are copied into the buffer a piece at a time, without a host copy of the whole tensor; the buffer made from the constructor's arguments is pinned by the accelerator when there is a GPU, so these copies run at full speed. The file is written, synced and closed when `save()` returns.
- `FastSafeReader(...).load(path, device='cpu')` returns what `safetensors.torch.load_file(path, device)` returns. It parses and checks the header, gives each tensor its own uninitialized storage on `device`, and reads them all with one `FastFileReader.batch()`: host tensors of at least `direct_min_bytes` (16 MiB by default) straight into their memory, and the others, and all GPU tensors, through the reader's page-locked windows (see `FastTorchReader` in the [torch README](../torch/README.md)).
```python
from deepspeed.io import FastSafeReader, FastSafeWriter
with FastSafeWriter(par=4, window_bytes=64 << 20) as writer:
    writer.save(model.state_dict(), 'model.safetensors')
with FastSafeReader(par=4, window_bytes=512 << 20) as reader:
    state_dict = reader.load('model.safetensors', device='cuda')
```
This needs a DeepSpeed version that includes `FastSafeWriter` and `FastSafeReader`, Linux, a file system that supports O_DIRECT, and a little-endian machine (safetensors files are little-endian, and these classes do not byteswap). DeepSpeed does not need the `safetensors` package for them; the scripts below do (0.7.0 was used), to compare with `save_file()` and `load_file()`.

There is no fallback to safetensors. `save()` raises, before it opens the file (an existing file is left as it is), what `save_file()` raises: `ValueError` for an object that is not a dict of tensors, and for sparse and non-contiguous tensors, and `RuntimeError` for tensors that share memory, such as tied embeddings. It also raises `ValueError` for a dtype that safetensors cannot store (`save_file()` raises `KeyError`) and for meta tensors, and `TypeError` for names or metadata that are not strings. The scripts below save tensors that share memory as `safetensors.torch.save_model()` does: `save_model_state_dict(model)` of `safetensors_utils.py` keeps the same one name of each group, drops the others, lists them in the metadata as `{dropped: kept}`, and makes every tensor contiguous. safetensors keeps the metadata in a hash map, so `save_file()` writes more than one metadata entry in an order that changes from call to call: with at most one entry, the two files are byte-identical; with more, they differ only in that order. `load()` raises `ValueError` for a header that safetensors rejects (too large, or offsets that do not cover the data exactly), for the dtypes that torch does not have (`F6_E2M3`, `F6_E3M2`) and for an `F4` tensor of odd last dimension, and `OSError` for a file system without O_DIRECT, all before anything is read. Unlike those of `load_file()` to host memory, which are views of one private mapping of the file, the tensors it returns do not share a storage, and host tensors of at least `direct_min_bytes` cannot be resized.

`safetensors_save_model.py` is the counterpart of [`torch_save_model.py`](../torch/torch_save_model.py): it saves a HF model's state dict with `save_file()` (labelled `test_save_file`) and with `FastSafeWriter.save()` (labelled `test_ds_aio_save_file`, with the DeepNVMe settings of `common_utils.py` and its pinned buffer allocated before the timing), and checks that the two files are the same (`--skip_verify` skips that). Both timings include syncing the file to storage. The two files are left in `--folder`. `--gpu` saves the model from GPU memory, and the script stops without a GPU. `save_file()` converts every tensor to bytes in host memory before it writes the file, so it needs host memory for the whole checkpoint, also with `--gpu`.
```
python safetensors_save_model.py --model phi3 --folder /mnt/nvme0 --gpu
```
`safetensors_load_model.py` is the counterpart of [`torch_load_model.py`](../torch/torch_load_model.py), with the same conventions: it writes the state dict once with `FastSafeWriter.save()`, then times `load_file()` and `FastSafeReader.load()` to GPU and to host memory, with the page cache of the file dropped before each timed load, an untimed warm-up load of a small file for each loader and device, the median of `--trials` loads, and the first load of each loader and device checked to be identical to the source. `load_file()` to host memory maps the file and reads nothing, so each timed load to host memory, of either loader, ends by reading one byte of each page of the result, in order, with one thread (touching the pages from torch's intra-op threads defeats the kernel's readahead). `--direct_min_mb` sets `direct_min_bytes` (0 reads every tensor through the windows). Without a GPU, only the loads to host memory run.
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
