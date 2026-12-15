# Core model

In `wound_composite.core`, a [layout](../../wound_composite/core/layout/layout.py)
defines the bushing centres, their axes and the strings that connect them. The
[templates](../../wound_composite/core/layout/templates.py) include a triad,
a regular grid and a sandwich layout.

## Inspect a layout

After [installation](../installation.md#check-the-core), run this in Python
to inspect the three-bushing example. Core examples need no IMPPY native build.

```python
from wound_composite.core.layout.templates import triad

layout = triad()
print(layout.x)           # one centre per row
print(layout.cells[0])    # indices of the first string's two bushings
```

Several strings can connect the same pair of bushings. Their endpoint
offsets distinguish them. `layout.orientation_array` gives the unit axis
of each bushing. `layout.mesh` gives the DOLFINx mesh.

## Run an example

From the checkout root inside the container, choose an example.

| Example                                         | Command                                            | Result                                                                                        |
| ----------------------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [PyVista](../../demo/core/visualise_pyvista.py) | `CI=1 python -B -P demo/core/visualise_pyvista.py` | Triad drawing in `demo/core/triad.pdf`                                                        |
| [Gmsh](../../demo/core/visualise_gmsh.py)       | `CI=1 python -B -P demo/core/visualise_gmsh.py`    | Three-dimensional mesh generated in memory                                                    |
| [Grid](../../demo/core/large.py)                | `python -B -P demo/core/large.py`                  | Serial nonlinear solve on a 20 × 20 grid. Compare both layouts in `demo/core/large/plot.pdf`. |

For interactive PyVista or Gmsh windows, use a graphical session with
`CI` unset.

## Receive bushing loads

Use [saved loads](../imppy/python_api.md#replay-a-saved-history) to try a
synthetic pulse or reuse an IMPPY run. To apply loads during the run, use
the [live callback](../imppy/python_api.md#send-loads-to-the-core-live).
Both examples map forces and moments to the core vertices. Supply your own
core solve to compute the response.
