# Example inputs

Pass each standard file and its matching advanced file to the driver.
Lengths are metres and times are seconds. See [launch instructions](../../docs/installation.md#run-a-case)
and the [recommended mechanics](../../docs/imppy/configuration_reference.md#choosing-a-model-path).

All shipped pairs use DC off with target damage/deletion, target geometric
removal and collapse removal on both bodies. With `erode_folded_bullet_cells=null`,
the automatic rule also removes confirmed projectile folds. Numerical removal
can delete unfailed material; inspect the removal and contact assessments.

| Standard input                                                       | Advanced input                                                           | Case and execution                                                                              |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| [Small plate/projectile](gmsh_dolfiny/plate_projectile.json)         | [Advanced](gmsh_dolfiny/plate_projectile.advanced.json)                  | 0.1 µs, 100 m/s; serial Python, one thread, visualization.                                      |
| [Al2024-T3](impact854_20us/al2024_t3.json)                           | [Advanced](impact854_20us/al2024_t3.advanced.json)                       | 20 µs, 854 m/s; native MPI with core lending.                                                   |
| [Armox comparison card](impact854_20us/armox500t_reference.json)     | [Advanced](impact854_20us/armox500t_reference.advanced.json)             | 20 µs, 854 m/s; native MPI with core lending.                                                   |
| [B32 plate](plate_b32/config_854_athermal_nodal.json)                | [Advanced](plate_b32/config_854_athermal_nodal.advanced.json)            | 20 µs, 854 m/s; native serial, four threads, distortion control off and numerical removal on.   |
| [Mini assembly](assembly_b32/config_four_flange_mini_80mm_20us.json) | [Advanced](assembly_b32/config_four_flange_mini_80mm_20us.advanced.json) | Two 80 × 80 × 4 mm plates and one four-flange bushing; 20 µs, 854 m/s, native MPI with lending. |
| [33 mm assembly](assembly_b32/config_four_flange_33mm.json)          | [Advanced](assembly_b32/config_four_flange_33mm.advanced.json)           | Two 100 × 100 × 4 mm plates, four bushings; geometry/mesh overrides only.                       |
| [5 × 5 assembly](assembly_b32/config_four_flange_5x5_450mm.json)     | [Advanced](assembly_b32/config_four_flange_5x5_450mm.advanced.json)      | 450 mm assembly with 25 bushings; geometry/mesh/impact/probe overrides.                         |

The last two pairs inherit the hemispherical projectile, WELDOX460E card and
serial Python execution with four allowed CPUs; the directory name does not
select a B32 projectile. For larger runs select native kernels or MPI.
To combine assembly geometry with the recommended mechanics, replace the
corresponding blocks of a recommended pair and align refinement zones with
the impact point. Keep each setting in only one file.

The impact and mini pairs use different B32 dimensions from the `b32core`
preset and the B32 plate pair; inspect the actual input. Their penalty
multipliers are case-specific inputs, not general material constants; use the
[penalty-selection procedure](../../docs/imppy/configuration_reference.md#choose-the-penalty-multiplier).
Bonded plates and bushings share nodes and use the same target material card.

Inputs selecting lending need the [MPI resource conditions](../../docs/installation.md#mpi-execution).
For serial cases, `execution.threads` must fit the allowed CPU count.
Pass the run directory to the inspector, for example
`python -B -m imppy.tools.inspect_run results/first-run`. The
[output guide](../../docs/imppy/output.md) explains completion and assessment separately.

For a script you can adapt, see [Python and live coupling](../../docs/imppy/python_api.md).
The executable
[Python API example](gmsh_dolfiny/contact_api.py) constructs a mesh, advances
accepted states and writes history/VTKHDF:

```sh
BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B demo/imppy/gmsh_dolfiny/contact_api.py --output results/new-api-run
```

Without `--output`, a serial run writes to a new temporary directory and
prints its path when it completes; MPI runs must name a directory every rank
can reach.

The API example does not produce the CLI's complete `run_status.json` assessment.
