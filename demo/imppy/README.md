# Example inputs

Each example needs both files in its row. Follow the [serial or MPI launch instructions](../../docs/imppy/running.md)
and choose a fresh output directory. For scripts, see the
[Python examples](../../docs/imppy/python_api.md).

| Standard input                                                       | Advanced input                                                           | Case and execution                                                                              |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| [Small plate/projectile](gmsh_dolfiny/plate_projectile.json)         | [Advanced](gmsh_dolfiny/plate_projectile.advanced.json)                  | 0.1 µs, 100 m/s, serial Python, one thread, visualization.                                      |
| [Al2024-T3](impact854_20us/al2024_t3.json)                           | [Advanced](impact854_20us/al2024_t3.advanced.json)                       | 20 µs, 854 m/s, native MPI with core lending.                                                   |
| [Armox comparison card](impact854_20us/armox500t_reference.json)     | [Advanced](impact854_20us/armox500t_reference.advanced.json)             | 20 µs, 854 m/s, native MPI with core lending.                                                   |
| [B32 plate](plate_b32/config_854_athermal_nodal.json)                | [Advanced](plate_b32/config_854_athermal_nodal.advanced.json)            | 20 µs, 854 m/s, native serial, four threads.                                                    |
| [Mini assembly](assembly_b32/config_four_flange_mini_80mm_20us.json) | [Advanced](assembly_b32/config_four_flange_mini_80mm_20us.advanced.json) | Two 80 × 80 × 4 mm plates and one four-flange bushing, 20 µs, 854 m/s, native MPI with lending. |
| [33 mm assembly](assembly_b32/config_four_flange_33mm.json)          | [Advanced](assembly_b32/config_four_flange_33mm.advanced.json)           | Two 100 × 100 × 4 mm plates, four bushings, geometry/mesh overrides only.                       |
| [5 × 5 assembly](assembly_b32/config_four_flange_5x5_450mm.json)     | [Advanced](assembly_b32/config_four_flange_5x5_450mm.advanced.json)      | 450 mm assembly with 25 bushings, geometry/mesh/impact/probe overrides.                         |

## What the inputs select

- All pairs disable distortion control and enable target damage, deletion and
  geometric removal. Both bodies allow collapse removal. With
  `erode_folded_bullet_cells=null`, the automatic rule also removes confirmed
  projectile folds. Check the [removal and contact assessments](../../docs/imppy/output.md)
  because numerical removal can delete unfailed material.
- The last two pairs use the default hemispherical projectile, WELDOX460E
  card and serial Python execution with four allowed CPUs. The directory
  name does not select a projectile. Bonded plates and bushings share
  nodes and use the same material card.
- The impact and mini examples differ from the B32 plate example and the
  `b32core` preset. Their [penalty multipliers](../../docs/imppy/configuration_reference.md#choose-the-penalty-multiplier)
  are case settings. Check the [CPU requirements for lending](../../docs/imppy/running.md#core-lending)
  before launching them.

When combining assembly geometry with a [model path](../../docs/imppy/configuration_reference.md#choosing-a-model-path),
replace the matching sections, check the refinement zones and define each
field once. Lengths are in metres and times in seconds.
