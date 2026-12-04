"""One physical spill file per benchmark service, read separately for each cold LoRA."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import mmap
import os
from pathlib import Path
import tempfile

import torch


RESIDENT_BYTES = 400 << 30
STAGING_BYTES = 10 << 30


def _aligned(size):
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


class SharedSSDPrefix:
    def __init__(self, directory, shape, dtype, layers, buffer_bytes):
        Path(directory).mkdir(parents=True, exist_ok=True)
        # Anonymous on Linux. Service exit, including a forced stop, releases the file.
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        self.shape = shape
        self.dtype = dtype
        self.layers = layers
        row = torch.empty(shape[1:], dtype=dtype)
        self.row_bytes = row.numel() * row.element_size()
        self.row_elements = row.numel()
        self.stride = _aligned(shape[0] * self.row_bytes)
        self.read_bytes = 0
        # One address range per worker. Pages are committed as reads arrive and
        # reused across requests. Every submitted read overwrites its slot.
        self.buffer = mmap.mmap(-1, buffer_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)

    def capture(self, pairs):
        # Write once, one layer at a time, before any O_DIRECT reader is admitted.
        for pair in pairs:
            for tensor in pair:
                data = memoryview(tensor.contiguous().numpy()).cast("B")
                if self.file.write(data) != len(data):
                    raise OSError("short write while creating the shared SSD prefix")
                self.file.seek(self.stride - len(data), os.SEEK_CUR)
        fd = self.file.fileno()
        os.ftruncate(fd, 2 * self.layers * self.stride)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)

    def prefetch(self, cold_count, tokens):
        """Yield one K/V pair per logical miss, in layer-major order, from a bounded ring."""
        if not cold_count or not tokens:
            return
        size = tokens * self.row_bytes
        stride = _aligned(size)
        pairs = self.layers * cold_count
        slots = min(pairs, len(self.buffer) // (2 * stride))
        if not slots:
            raise ValueError("SSD prefetch buffer cannot fit one layer's selected K/V")

        def read(index, slot):
            layer = index // cold_count
            for side in range(2):
                start = (2 * slot + side) * stride
                offset = (2 * layer + side) * self.stride
                with memoryview(self.buffer)[start:start + stride] as destination:
                    n = os.preadv(self.file.fileno(), [destination], offset)
                if n != stride:
                    raise OSError(f"short direct read of SSD prefix at {offset}: {n}/{stride}")
                self.read_bytes += n
            return slot

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-ssd") as reader:
            pending = deque(reader.submit(read, i, i) for i in range(slots))
            try:
                for index in range(pairs):
                    slot = pending.popleft().result()
                    yield tuple(torch.frombuffer(self.buffer, dtype=self.dtype,
                                                 count=tokens * self.row_elements,
                                                 offset=(2 * slot + side) * stride).view(tokens, *self.shape[1:])
                                for side in range(2))
                    # The uploader has copied this pair into its pinned slabs.
                    if index + slots < pairs:
                        pending.append(reader.submit(read, index + slots, slot))
            finally:
                for future in pending:
                    future.cancel()
