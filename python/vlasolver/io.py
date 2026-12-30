"""File writers for independent simulation snapshots."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np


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
            self._pending = self._pool.submit(
                self._write, path, arrays, deepcopy(attrs), first, last
            )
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


def uniform_keys(n):
    """Row-major cell indices ``(i, j)`` for every active cell."""
    i, j = np.indices(n, dtype=np.int64).reshape(2, -1)
    return np.column_stack((i, j))


def quad_mesh(indices, origin, size, n):
    """Deduplicate quad corners on the uniform lattice in solver order."""
    corners = indices[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    stride = int(n[1]) + 1
    ids, connectivity = np.unique(
        corners[..., 0] * stride + corners[..., 1], return_inverse=True
    )
    points = np.zeros((len(ids), 3))
    points[:, :2] = origin + np.column_stack(divmod(ids, stride)) * (np.array(size) / n)
    return points, connectivity.ravel().astype(np.int64)


class SnapshotWriter(Writer):
    """One compressed VTKHDF unstructured grid per completed output step."""

    extension = ".hdf"

    def __init__(self, *args):
        super().__init__(*args)
        self._times = {}

    def _write(self, path, arrays, attrs, first, last):
        import h5py
        import json

        temporary = path.with_suffix(".hdf.part")
        with h5py.File(temporary, "w") as output:
            vtk = output.create_group("VTKHDF")
            vtk.attrs["Version"] = np.array([1, 0], dtype=np.int64)
            vtk.attrs["Type"] = np.bytes_("UnstructuredGrid")
            meta = output.create_group("VLASolver")
            meta.attrs.update(attrs)
            n = tuple(int(v) for v in attrs["base_n"])
            indices = uniform_keys(n)
            points, connectivity = quad_mesh(indices, attrs["origin"], attrs["size"], n)
            vtk["NumberOfPoints"] = [len(points)]
            vtk["NumberOfCells"] = [len(indices)]
            vtk["NumberOfConnectivityIds"] = [len(connectivity)]
            compression = dict(compression="gzip", compression_opts=1, shuffle=True)
            vtk.create_dataset("Points", data=points, **compression)
            vtk.create_dataset("Connectivity", data=connectivity, **compression)
            vtk.create_dataset(
                "Offsets",
                data=np.arange(0, len(connectivity) + 1, 4, dtype=np.int64),
                **compression,
            )
            vtk.create_dataset(
                "Types", data=np.full(len(indices), 9, dtype=np.uint8), **compression
            )
            cells = vtk.create_group("CellData")
            velocity = meta.create_group("species")
            for i, row in enumerate(json.loads(attrs["species"])):
                group = velocity.create_group(str(i))
                group.attrs.update(row)
                for axis, x, length, count in zip(
                    ("vx", "vy"), row["origin"], row["size"], row["n"]
                ):
                    group[axis + "_edges"] = np.linspace(x, x + length, count + 1)
                    group[axis] = x + (np.arange(count) + 0.5) * (length / count)
                name = "f_" + row["name"]
                if name in arrays:
                    group.create_dataset("f", data=arrays.pop(name), **compression)
            for key, values in arrays.items():
                if key == "E" and np.ndim(values) == 2 and np.shape(values)[1] == 2:
                    values = np.column_stack((values, np.zeros(len(values))))
                cells.create_dataset(key, data=values, **compression)
        temporary.replace(path)
        self._times[attrs["step"]] = dict(name=path.name, time=attrs["time"])
        series = path.with_name(self._prefix + ".hdf.series")
        pending = series.with_suffix(".series.part")
        pending.write_text(
            json.dumps(
                {
                    "file-series-version": "1.0",
                    "files": [self._times[k] for k in sorted(self._times)],
                }
            )
        )
        pending.replace(series)


def write_vtu(snapshot, path, fields=("phi", "E"), *, shape=None):
    """Export uniform cells, or conservative averages on another uniform grid."""
    from xml.etree import ElementTree as xml

    mesh = snapshot.mesh
    if shape is None:
        n = mesh.n
    else:
        from .grid import _resolve

        n, _, _ = _resolve(shape, None, mesh.origin, mesh.size, None, None)
    indices = uniform_keys(n)
    points, ids = quad_mesh(indices, mesh.origin, mesh.size, n)
    count = len(indices)
    root = xml.Element(
        "VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian"
    )
    piece = xml.SubElement(
        xml.SubElement(root, "UnstructuredGrid"),
        "Piece",
        NumberOfPoints=str(len(points)),
        NumberOfCells=str(count),
    )

    def add(group, name, data, dtype="Float64"):
        data = np.asarray(data)
        item = xml.SubElement(
            group,
            "DataArray",
            Name=name,
            type=dtype,
            format="ascii",
            NumberOfComponents=str(data.shape[1] if data.ndim == 2 else 1),
        )
        item.text = " ".join(map(str, data.ravel()))

    add(xml.SubElement(piece, "Points"), "Points", points)
    cells = xml.SubElement(piece, "Cells")
    add(cells, "connectivity", ids, "Int64")
    add(cells, "offsets", np.arange(4, 4 * count + 1, 4), "Int64")
    add(cells, "types", np.full(count, 9), "UInt8")
    data = xml.SubElement(piece, "CellData")
    for name in fields:
        field = snapshot[name]
        values = field.values
        if values.ndim > 2:
            raise ValueError("VTU export expects spatial scalars or vectors")
        if shape is not None:
            values = field.to_uniform(n).reshape((count, *values.shape[1:]))
        if name == "E":
            values = np.column_stack((values, np.zeros(count)))
        add(data, name, values)
    xml.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
