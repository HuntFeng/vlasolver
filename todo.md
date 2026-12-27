- [x] bug: poisson example main.py missing
- [ ] improve the python API design

Here is the API design I want to have

- sim.set_eta, rename to sim.set_surface
```python
def surface(x: float, y: float) -> float:
   return x**2 + y**2 - 1.0 
sim.set_surface(surface)
```

- sim.set_eps rename to set_permittivity
```python
def permittivity(x: float, y: float) -> float:
    return 1.0 if surface(x, y) > 0 else 1000.0
sim.set_permittivity(permittivity)
```

- sim.set_phi rename to set_potential
```python
def potential(x: float, y: float) -> float:
    return ...
sim.set_potential(potential)
```

- Writer only keep the following args
```python
class Writer:
    def __init__(self, path, prefix="output", async_write=True)
        ...
```

- Make a new Diagnostic class
```python
class Diagnostic:
    def __init__(self, fields: List=None, period: int=None, derived=None, path="./", prefix="output", async_write=True, format="h5"):
    # format="h5" means default uses HDF5Writer

diag = Diagnostic(...)
sim.add_diagnostic(diag)
```

- I wonder if we can remove centers, velocity_centers in `Config` class? Instead, maybe we can expose the center() and velocity_centers() through `vlasolver.Grid` class?



- [ ] enhance: don't use common.py, explicitly setup the main.py in each example
