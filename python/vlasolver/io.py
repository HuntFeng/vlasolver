"""Optional HDF5 diagnostics for the Python simulation scheduler."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from pathlib import Path


class HDF5Writer:
    """Write one file per callback, including ghost cells.

    Writes are asynchronous by default. Set async_write=False for synchronous writes.
    Use `with HDF5Writer(...) as writer:` around initialization
    and all run segments to overlap file I/O with native advances. The next
    callback, flush(), or context exit waits for pending I/O and reports errors.
    Only the calling thread accesses the simulation. Pass derived={name: callback}
    to compute a requested field from callback(sim) on that thread. Each callback
    returns a spatial NumPy array including ghost cells.
    """

    def __init__(self, path, fields, *, attrs=None, prefix="output", digits=5,
                 async_write=True, derived=None):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("Install HDF5 support with pip install 'vlasolver[io]'") from exc

        self._h5py = h5py
        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._fields = tuple(dict.fromkeys(fields))
        self._derived = dict(derived or {})
        self._attrs = asdict(attrs) if is_dataclass(attrs) else dict(attrs or {})
        self._prefix = prefix
        self._digits = digits
        self._async = async_write
        self._pool = None
        self._pending = None

    def __enter__(self):
        if self._async:
            if self._pool is not None:
                raise RuntimeError("Writer is already active")
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hdf5")
        return self

    def __exit__(self, *exc):
        try:
            self.flush()
        finally:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None

    def flush(self):
        """Wait for the last file and propagate any write failure."""
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def __call__(self, sim):
        if self._async and self._pool is None:
            raise RuntimeError("Use async_=True inside a with HDF5Writer(...) block")
        self.flush()
        path = self._path / f"{self._prefix}_{sim.step_index:0{self._digits}d}.h5"
        densities = {"n" + s.name: i for i, s in enumerate(sim.species)}
        distributions = {"f" + s.name: i for i, s in enumerate(sim.species)}
        arrays = {}
        requested_f = []
        for name in self._fields:
            if name in distributions:
                requested_f.append(name)
            elif name in densities:
                arrays[name] = sim.get_n(densities[name])
            elif name in ("phi", "Ex", "Ey", "eta", "rho", "eps_p", "eps_m"):
                arrays[name] = getattr(sim, "get_" + name)()
            elif name in self._derived:
                field = self._derived[name](sim)
                if field.shape != tuple(sim.grid.shape[:2]):
                    raise ValueError(f"{name} must include spatial ghost cells")
                arrays[name] = field.copy()
            else:
                arrays[name] = sim.get_diagnostic(name)

        # Finish earlier distributions before copying the next large 4D array.
        # The last batch can overlap the next advance.
        first = True
        for name in requested_f[:-1]:
            self._write(path, {name: sim.get_f(distributions[name])}, first, last=False)
            first = False
        if requested_f:
            name = requested_f[-1]
            arrays[name] = sim.get_f(distributions[name])
        if self._pool is None:
            self._write(path, arrays, first, last=True)
        else:
            self._pending = self._pool.submit(self._write, path, arrays, first, last=True)

    def _write(self, path, arrays, first, last):
        # Publish only after all datasets have been written and the file closed.
        temporary = path.with_suffix(".h5.part")
        with self._h5py.File(temporary, "w" if first else "r+") as output:
            if first:
                output.attrs.update(self._attrs)
            group = output.require_group("VTKHDF/CellData")
            for name, array in arrays.items():
                group.create_dataset(name, data=array.ravel(order="C"), dtype="f8")
        arrays.clear()  # Drop buffers before the executor signals completion.
        if last:
            temporary.replace(path)
