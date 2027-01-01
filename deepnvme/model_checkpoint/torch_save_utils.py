import time
import torch
import os
import deepspeed
from deepspeed.ops.op_builder import AsyncIOBuilder, GDSBuilder
from deepspeed.io import MockFileWriter, PyFileWriter, FastFileWriter, FastFileWriterConfig, FastTorchWriter
from deepspeed.accelerator import get_accelerator

AIO_QUEUE_DEPTH = 8
AIO_BLOCK_SIZE = 8 * (1024**2)
AIO_INTRA_OP_PARALLEL = 1
AIO_SINGLE_SUBMIT = False
AIO_OVERLAP_EVENTS = False
PINNED_BUFFER_MB = 64

def load_io_ops(args):
    if AsyncIOBuilder().is_compatible(): 
        AsyncIOBuilder().load(verbose=False)
    if args.gpu and GDSBuilder().is_compatible():
        GDSBuilder().load(verbose=False)


def _get_aio_handle():
    h = AsyncIOBuilder().load(verbose=False).aio_handle(block_size=AIO_BLOCK_SIZE,
                                           queue_depth=AIO_QUEUE_DEPTH,
                                           single_submit=AIO_SINGLE_SUBMIT,
                                           overlap_events=AIO_SINGLE_SUBMIT,
                                           intra_op_parallelism=AIO_INTRA_OP_PARALLEL)
    return h

def _get_gds_handle():
    h = GDSBuilder().load(verbose=False).gds_handle(block_size=AIO_BLOCK_SIZE,
                                    queue_depth=AIO_QUEUE_DEPTH,
                                    single_submit=AIO_SINGLE_SUBMIT,
                                    overlap_events=AIO_SINGLE_SUBMIT,
                                    intra_op_parallelism=AIO_INTRA_OP_PARALLEL)
    return h

def test_save(file, buffer, args):
    st = time.time()
    torch.save(f=file,
               obj=buffer,
               _use_new_zipfile_serialization=args.zipfile)
    return time.time() - st


def test_ds_mock_save(file, buffer, args):
    st = time.time()
    ds_mock_writer = MockFileWriter(file)
    ds_mock_writer.save(buffer, use_zipfile=args.zipfile)
    ds_mock_writer.close()  # Force flush to storage
    write_sec = time.time() - st
    if not args.no_statistics:
        ds_mock_writer._dump_state()
    return write_sec


def test_ds_py_save(file, buffer, args):
    st = time.time()
    ds_py_writer = PyFileWriter(file)
    ds_py_writer.save(buffer, use_zipfile=args.zipfile)
    ds_py_writer.close()  # Force flush to storage
    write_sec = time.time() - st
    if not args.no_statistics:
        ds_py_writer._dump_state()
    return write_sec

def _get_aio_components(args):
    h = _get_aio_handle()
    pinned_memory = torch.zeros(args.io_buffer_mb * (1024**2),
                                dtype=torch.uint8,
                                device='cpu').pin_memory()
    return h, pinned_memory

def _get_gds_components(args):
    h = _get_gds_handle()
    pinned_memory = torch.empty(args.io_buffer_mb * (1024**2), 
                                dtype=torch.uint8, 
                                device=get_accelerator().current_device_name())
    h.pin_device_tensor(pinned_memory)
    return h, pinned_memory



def _test_ds_gds_fast_save(file, buffer, args):
    # FastTorchWriter needs a page-locked buffer in host memory, so the GDS (device) buffer is written through a
    # FastFileWriter, which takes the torch.save() stream path for it: the writer is the file object of torch.save().
    h, pinned_memory = _get_gds_components(args)
    st = time.time()
    fast_writer_config = FastFileWriterConfig(dnvme_handle=h,
                                  pinned_tensor=pinned_memory,
                                  double_buffer=not args.single_io_buffer,
                                  num_parallel_writers=1,
                                  writer_rank=0)

    ds_fast_writer = FastFileWriter(file_path=file,
                                    config=fast_writer_config)
    ds_fast_writer.save(buffer, use_zipfile=args.zipfile)
    ds_fast_writer.close()  # Force flush to storage
    write_sec = time.time() - st
    if not args.no_statistics:
        ds_fast_writer._dump_state()
    return write_sec


def _test_ds_fast_save(file, buffer, args, use_gds):
    if use_gds:
        return _test_ds_gds_fast_save(file, buffer, args)
    if not args.zipfile:
        raise ValueError('FastTorchWriter writes the zipfile format only; pass --zipfile.')
    h, pinned_memory = _get_aio_components(args)
    st = time.time()
    fast_writer_config = FastFileWriterConfig(dnvme_handle=h,
                                  pinned_tensor=pinned_memory,
                                  double_buffer=not args.single_io_buffer)
    # save() writes the zip file's tensor data through the pinned buffer with DeepNVMe, in parallel, without any change
    # to torch. It raises, before it opens the file, for what it cannot write in this way: there is no fallback to
    # torch.save().
    with FastTorchWriter(config=fast_writer_config) as writer:
        writer.save(buffer, file)  # the file is written, synced and closed when this returns
    return time.time() - st


def test_ds_aio_fast_save(file, buffer, args):
    return _test_ds_fast_save(file, buffer, args, False)

def test_ds_gds_fast_save(file, buffer, args):
    return _test_ds_fast_save(file, buffer, args, True)
