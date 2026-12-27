"""File writers for independent simulation snapshots."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path


class Writer:
    """Manage a single pending write. Call close() after standalone use."""

    def __init__(self, path, prefix="output", async_write=True):
        self._path = Path(path)
        self._prefix = prefix
        self._pool = ThreadPoolExecutor(max_workers=1) if async_write else None
        self._pending = None
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def flush(self):
        """Wait for the last file and propagate any write failure."""
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def close(self):
        try:
            self.flush()
        finally:
            self._closed = True
            if self._pool is not None:
                self._pool.shutdown()

    def write(self, step, data, *, attrs=None):
        """Write a mapping of dataset names to arrays, snapshotting for async I/O."""
        self.flush()
        arrays = {k: v.copy() for k, v in data.items()} if self._pool else dict(data)
        self._write_batch(step, arrays, attrs=attrs, first=True, last=True)

    def _write_batch(self, step, arrays, *, attrs, first, last):
        """Take ownership of a batch. Only the final batch may run asynchronously."""
        if self._closed:
            raise RuntimeError("Writer is closed")
        self.flush()
        self._path.mkdir(parents=True, exist_ok=True)
        path = self._path / f"{self._prefix}_{step:06d}{self.extension}"
        if self._pool and last:
            self._pending = self._pool.submit(self._write, path, arrays, deepcopy(attrs), first, last)
        else:
            self._write(path, arrays, attrs, first, last)

    def _write(self, path, arrays, attrs, first, last):
        raise NotImplementedError


class HDF5Writer(Writer):
    """Publish flattened double-precision datasets after the file closes."""

    extension = ".h5"

    def _write(self, path, arrays, attrs, first, last):
        import h5py

        temporary = path.with_suffix(".h5.part")
        with h5py.File(temporary, "w" if first else "r+") as output:
            if first and attrs:
                output.attrs.update(attrs)
            group = output.require_group("VTKHDF/CellData")
            for name, array in arrays.items():
                group.create_dataset(name, data=array.ravel(order="C"), dtype="f8")
        arrays.clear()
        if last:
            temporary.replace(path)
