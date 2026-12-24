"""Save and load the safetensors format with DeepNVMe.

fast_save_file(tensors, path, config=...) writes the file that safetensors.torch.save_file(tensors, path) writes,
through the page-locked buffer of a FastFileWriter. fast_load_file(path, device, reader=...) returns what
safetensors.torch.load_file(path, device) returns, with every tensor read by one FastFileReader batch.

The file is an 8-byte little-endian header length N, N bytes of JSON (padded with spaces to a multiple of 8), and the
tensor bytes. The header lists the tensors by descending dtype (in the order of safetensors' Dtype enum, which is by
alignment), then by name, with offsets relative to the end of the header, and starts with "__metadata__" when there is
metadata. safetensors keeps the metadata in a Rust HashMap, so save_file writes several metadata entries in an order
that changes from call to call; fast_save_file writes them in the order of the dict, and the two files then differ
only in that order (same_safetensors_file).
"""
import json
import os
import struct
import sys

import torch
from safetensors.torch import _find_shared_tensors, _remove_duplicate_names
from deepspeed.io import FastFileWriter, FastFileWriterConfig
from torch_save_utils import _get_aio_handle

MAX_HEADER_BYTES = 100_000_000  # safetensors does not read a larger header

# safetensors' Dtype in declaration order, the order of increasing alignment; with the width of an element in bits.
DTYPE_BITS = {
    'BOOL': 8,
    'F4': 4,
    'F6_E2M3': 6,
    'F6_E3M2': 6,
    'U8': 8,
    'I8': 8,
    'F8_E5M2': 8,
    'F8_E4M3': 8,
    'F8_E8M0': 8,
    'I16': 16,
    'U16': 16,
    'F16': 16,
    'BF16': 16,
    'I32': 32,
    'U32': 32,
    'F32': 32,
    'C64': 64,
    'F64': 64,
    'I64': 64,
    'U64': 64,
}
_DTYPE_RANK = {name: i for i, name in enumerate(DTYPE_BITS)}
_TORCH_NAMES = {
    'BOOL': 'bool',
    'F4': 'float4_e2m1fn_x2',  # two 4-bit elements per byte: the header's last dimension is twice torch's
    'U8': 'uint8',
    'I8': 'int8',
    'F8_E5M2': 'float8_e5m2',
    'F8_E4M3': 'float8_e4m3fn',
    'F8_E8M0': 'float8_e8m0fnu',
    'I16': 'int16',
    'U16': 'uint16',
    'F16': 'float16',
    'BF16': 'bfloat16',
    'I32': 'int32',
    'U32': 'uint32',
    'F32': 'float32',
    'C64': 'complex64',
    'F64': 'float64',
    'I64': 'int64',
    'U64': 'uint64',
}
# The F6 dtypes have no torch dtype, and the others need a recent enough torch.
TORCH_DTYPES = {name: getattr(torch, attr) for name, attr in _TORCH_NAMES.items() if hasattr(torch, attr)}
DTYPE_NAMES = {dtype: name for name, dtype in TORCH_DTYPES.items()}


def _check_little_endian():
    # The file is little-endian; safetensors byteswaps on a big-endian machine, and these functions do not.
    if sys.byteorder != 'little':
        raise NotImplementedError(f'safetensors files are little-endian, but this machine is {sys.byteorder}-endian')


def safetensors_header(tensors, metadata=None):
    """The bytes that safetensors.torch.save_file(tensors, path, metadata) writes before the tensor data (length and
    padded JSON), and [(name, tensor)] in the order of their data in the file.

    Raises, before anything is written, what save_file raises for: an object that is not a dict of tensors (ValueError),
    sparse tensors (ValueError), tensors that share memory (RuntimeError: see save_model_state_dict), and non-contiguous
    tensors (ValueError). Also raises for what save_file fails on in other ways: a dtype that safetensors cannot store
    (ValueError; save_file raises KeyError), names or metadata that are not strings (TypeError), meta tensors, a tensor
    named "__metadata__", an F4 tensor of no dimensions (ValueError), and a header of more than 100 MB
    (ValueError)."""
    if not isinstance(tensors, dict):
        raise ValueError(f'Expected a dict of [str, torch.Tensor] but received {type(tensors)}')
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise ValueError(f'Key `{name}` is invalid, expected torch.Tensor but received {type(t)}')
    sparse = [name for name, t in tensors.items() if t.layout != torch.strided]
    if sparse:
        raise ValueError(f'You are trying to save sparse tensors: `{sparse}` which safetensors does not support.')
    shared = [names for names in _find_shared_tensors(tensors) if len(names) > 1]
    if shared:
        raise RuntimeError(f'Some tensors share memory, which safetensors does not save: {shared}. Remove all but one '
                           'name of each, as save_model_state_dict does.')
    for name, t in tensors.items():
        if not isinstance(name, str):
            raise TypeError(f'tensor names must be strings, not {type(name).__name__}')
        if not t.is_contiguous():
            raise ValueError(f'You are trying to save a non contiguous tensor: `{name}`; call `.contiguous()` first.')
        if t.dtype not in DTYPE_NAMES:
            raise ValueError(f'`{name}` has dtype {t.dtype}, which safetensors cannot store')
        if t.device.type == 'meta':
            raise ValueError(f'`{name}` is a meta tensor, which has no data to save')
        if t.dtype == TORCH_DTYPES.get('F4') and t.dim() == 0:
            raise ValueError(f'`{name}`: safetensors cannot store an F4 tensor of no dimensions')
    if metadata is not None:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise TypeError('metadata must map strings to strings')
        if '__metadata__' in tensors:
            raise ValueError('a tensor named `__metadata__` cannot be saved with metadata')

    entries = sorted(tensors.items(), key=lambda kv: (-_DTYPE_RANK[DTYPE_NAMES[kv[1].dtype]], kv[0]))
    header = {} if metadata is None else {'__metadata__': metadata}
    offset = 0
    for name, t in entries:
        dtype = DTYPE_NAMES[t.dtype]
        shape = list(t.shape)
        if dtype == 'F4':
            shape[-1] *= 2
        nbytes = t.numel() * t.element_size()
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [offset, offset + nbytes]}
        offset += nbytes
    # serde_json's compact form: no spaces, UTF-8 rather than \u escapes, and the same escapes of control characters.
    text = json.dumps(header, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 8)
    if len(text) > MAX_HEADER_BYTES:
        raise ValueError(f'the header of {len(text)} bytes is larger than safetensors reads ({MAX_HEADER_BYTES})')
    return struct.pack('<Q', len(text)) + text, entries


def _byte_view(t):
    """The bytes of the contiguous tensor t as a 1-D uint8 tensor on its device (any dtype, also complex and F4)."""
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage(),
                                                                   t.storage_offset() * t.element_size(),
                                                                   (t.numel() * t.element_size(), ))


def fast_writer_config(io_buffer_mb, single_io_buffer=False):
    """A FastFileWriterConfig with the DeepNVMe handle of torch_save_utils.py and an I/O buffer of io_buffer_mb MiB.
    The buffer is pinned by CUDA when there is a GPU, so that GPU tensors are copied into it at full speed, and locked
    by DeepNVMe otherwise: torch cannot pin memory without a GPU. It is not freed."""
    h = _get_aio_handle()
    nbytes = io_buffer_mb * (1024**2)
    if torch.cuda.is_available():
        buffer = torch.zeros(nbytes, dtype=torch.uint8, device='cpu').pin_memory()
    else:
        buffer = h.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
    return FastFileWriterConfig(dnvme_handle=h, pinned_tensor=buffer, double_buffer=not single_io_buffer)


def fast_save_file(tensors, filename, metadata=None, *, config):
    """safetensors.torch.save_file(tensors, filename, metadata) with the file written by DeepNVMe through the I/O
    buffer of config (a FastFileWriterConfig, such as fast_writer_config's).

    The header and then the bytes of each tensor are copied into the buffer, which is written to the file with O_DIRECT
    each time it fills (with double_buffer, one half is written while the other is filled). Tensors on a GPU are
    copied from GPU memory into the buffer, a buffer at a time, without a copy of the whole tensor in host memory. The
    file is written, synced and closed when this returns. Raises what safetensors_header raises before the file is
    opened (an existing file is then left as it is)."""
    _check_little_endian()
    header, entries = safetensors_header(tensors, metadata)
    writer = FastFileWriter(file_path=os.fspath(filename), config=config)
    try:
        writer.write(header)
        for _, t in entries:
            if t.numel():
                # FastFileWriter.write takes a bytes-like object and copies it into a new tensor first; this fills
                # the I/O buffer from the tensor (on the host or a GPU) directly.
                writer._write_from_tensor(_byte_view(t))
    finally:
        writer.close()


def read_header(filename):
    """(file offset of the tensor data, [(name, info)] in the order of their data, metadata or None) of the safetensors
    file filename, where info is the header's {'dtype', 'shape', 'data_offsets'}. Raises ValueError for what
    safetensors rejects: a short or oversized header, and offsets that do not cover the data exactly."""
    size = os.path.getsize(filename)
    with open(filename, 'rb') as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise ValueError(f'{filename}: header too small')
        n, = struct.unpack('<Q', prefix)
        if n > MAX_HEADER_BYTES:
            raise ValueError(f'{filename}: header of {n} bytes is too large')
        if 8 + n > size:
            raise ValueError(f'{filename}: header of {n} bytes is longer than the file')
        header = json.loads(f.read(n).decode('utf-8'))
    metadata = header.pop('__metadata__', None)
    entries = sorted(header.items(), key=lambda kv: tuple(kv[1]['data_offsets']))
    end = 0
    for name, info in entries:
        begin, stop = info['data_offsets']
        if begin != end or stop < begin:
            raise ValueError(f'{filename}: `{name}` has invalid offsets {info["data_offsets"]}')
        if info['dtype'] not in DTYPE_BITS:
            raise ValueError(f'{filename}: `{name}` has unknown dtype {info["dtype"]}')
        nbits = DTYPE_BITS[info['dtype']]
        for d in info['shape']:
            nbits *= d
        if nbits % 8 != 0 or stop - begin != nbits // 8:
            raise ValueError(f'{filename}: `{name}` has {stop - begin} bytes, not those of its dtype and shape')
        end = stop
    if 8 + n + end != size:
        raise ValueError(f'{filename}: the header describes {end} bytes of data, but the file has {size - 8 - n}')
    return 8 + n, entries, metadata


def _torch_dtype_and_shape(name, info):
    dtype = TORCH_DTYPES.get(info['dtype'])
    if dtype is None:
        raise ValueError(f'`{name}` has dtype {info["dtype"]}, which has no torch dtype in torch {torch.__version__}')
    shape = list(info['shape'])
    if info['dtype'] == 'F4':
        if not shape or shape[-1] % 2:
            raise ValueError(f'`{name}`: F4 needs an even last dimension in torch, not shape {shape}')
        shape[-1] //= 2
    return dtype, shape


def fast_load_file(filename, device='cpu', *, reader):
    """safetensors.torch.load_file(filename, device) with the tensor bytes read by DeepNVMe.

    The header is parsed and checked as safetensors does, then every tensor gets its own storage on device (a string,
    a torch.device, or an int for a CUDA device, as in load_file), all of which one FastFileReader.batch of reader
    fills. Host tensors of at least reader.direct_min_bytes are read straight into their memory; the others, and all
    GPU tensors, through the reader's page-locked windows. The tensors are complete when this returns, in the order of
    their data in the file, as with load_file (which puts tensors of no bytes, which share an offset, in a random
    order; here they keep the order of the header). Unlike those of load_file to the host, which are views of a
    private mapping of the file, they do not share a storage, and the host ones of at least direct_min_bytes cannot be
    resized. Raises ValueError for a malformed header and a dtype that torch does not have (F6), and OSError if the
    file system does not support O_DIRECT, before anything is read."""
    _check_little_endian()
    device = torch.device(f'cuda:{device}' if isinstance(device, int) else device)
    start, entries, _ = read_header(filename)
    layout = [(name, info, *_torch_dtype_and_shape(name, info)) for name, info in entries]
    batch = reader.batch(filename)
    tensors = {}
    for name, info, dtype, shape in layout:
        begin, end = info['data_offsets']
        storage = batch.add(start + begin, end - begin, device)
        tensors[name] = torch.empty(0, dtype=dtype, device=storage.device).set_(storage, 0, shape)
    batch.read()
    return tensors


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


def same_safetensors_file(path_a, path_b, chunk_bytes=64 << 20):
    """'identical' if the two files are byte-identical, 'metadata order' if they differ only in the order of the
    metadata entries (which save_file does not keep), and raises AssertionError otherwise."""
    start_a, start_b = (read_header(p)[0] for p in (path_a, path_b))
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
