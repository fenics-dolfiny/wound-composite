# Core model

A `wound_composite.core` layout describes the bushing centres, their
orientations and the strings that connect them. The [layout templates](../../wound_composite/core/layout/templates.py)
include a three-bushing example (`triad`) and a regular grid.

Follow the [shared installation guide](../installation.md) and
[check the core](../installation.md#check-the-core). The core examples
run without IMPPY's native modules.

- [PyVista](../../demo/core/visualise_pyvista.py) displays the triad or saves it as a PDF.
- [Gmsh](../../demo/core/visualise_gmsh.py) builds the triad geometry and generates a three-dimensional mesh.
- [Grid example](../../demo/core/large.py) solves a nonlinear problem on a 20 × 20 grid in serial and plots the undeformed and deformed layouts.

To apply bushing loads from IMPPY to a core layout,
[receive forces and moments at each step](../imppy/python_api.md#send-loads-to-the-core-live) or
[replay a saved history](../imppy/python_api.md#replay-a-saved-history).
