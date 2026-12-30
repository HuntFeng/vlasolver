"""Plot uniform snapshot meshes and fields with matplotlib.

Matplotlib is an optional dependency imported inside the functions, so
``import vlasolver.plot`` works without it.
"""

import numpy as np


def _collection(mesh, values, ax, mask_solid, **kwargs):
    from matplotlib.collections import PolyCollection

    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.gca()
    keep = slice(None)
    if mask_solid and mesh.solid is not None:
        keep = ~mesh.solid
    artist = PolyCollection(mesh.vertices[keep], **kwargs)
    if values is not None:
        artist.set_array(values[keep])
    ax.add_collection(artist)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return artist


def native_mesh(mesh, ax=None, *, mask_solid=False, **kwargs):
    """Draw cell outlines at native resolution."""
    kwargs.setdefault("facecolors", "none")
    kwargs.setdefault("edgecolors", "0.3")
    kwargs.setdefault("linewidths", 0.35)
    return _collection(mesh, None, ax, mask_solid, **kwargs)


def native_field(field, ax=None, *, component=None, mask_solid=True, **kwargs):
    """Draw a scalar or a named component. Vector fields default to magnitude."""
    values = field.values
    if component is not None:
        if values.ndim != 2:
            raise ValueError("Select a component of a multi-component field")
        if isinstance(component, str):
            component = field.components.index(component)
        values = values[:, component]
    elif values.ndim == 2 and field.name == "E":
        values = np.linalg.norm(values, axis=1)
    elif values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError("Plot a scalar field or select one component")
    kwargs.setdefault("edgecolors", "none")
    vmin, vmax = kwargs.pop("vmin", None), kwargs.pop("vmax", None)
    artist = _collection(field.mesh, values, ax, mask_solid, **kwargs)
    artist.set_clim(vmin, vmax)
    return artist
