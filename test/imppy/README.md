# Test coverage and selection

For dependencies, CPU allocation and combined coverage, see
[builds and tests](../../docs/development.md). The IMPPY tests check numerical
consistency and software behaviour. Physical validation requires measurements.

## Choose a check

Run from the checkout root inside the container after installing the
[test tools](../../docs/development.md#joint-checks) and running `make native`.

| Target                                           | What it checks                                                                |
| ------------------------------------------------ | ----------------------------------------------------------------------------- |
| `make check-install`                             | Dependencies, native loading, rigid translation and VTKHDF readback           |
| `make check-install-mpi`                         | Distributed installation, rank placement and startup failures                 |
| `make check-features`, `make check-features-mpi` | Serial and distributed model paths, removal and recovery                      |
| `make check-lending`                             | Contact and material work on borrowed CPUs, delay reports and native counters |

Serial and MPI checks skip different cases. Each MPI target runs three
ranks, each with its own pytest session and caching disabled. Never run
the whole suite under MPI or add xdist workers to a rank. The build and
worker tests launch their own subprocesses.

Select a single file or test from the serial suite with pytest.

```bash
python -B -m pytest test/imppy/test_constitutive_increment.py -v
python -B -m pytest test/imppy/test_features.py -k test_finite_material_motion -v
```

Pytest collects functions and `unittest.TestCase` methods and reports
`subTest` blocks separately. The [driver tests](test_driver.py) also run
the [Python API example](../../demo/imppy/gmsh_dolfiny/contact_api.py).

## Test files

| Files                                                            | Responsibility                                                                | Entry point                                    |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------- |
| `test_installation.py`                                           | Installed modules, distributed mesh, assembly and output                      | `check-install`, `check-install-mpi`           |
| `test_features.py`, `_feature_*.py`                              | Mesh, materials, stabilization, contact, removal, coupling, runtime, output   | `check-features`, `check-features-mpi`         |
| `test_loads.py`                                                  | Bushing archives, impulse-preserving resampling and nodal load assignment     | `make test`                                    |
| `test_driver.py`                                                 | CLI completion, interruption, failed output and cleanup after a failed step   | `make test`                                    |
| `test_config_inputs.py`                                          | Commented input, environment overrides, material fields and wave speeds       | `make test`                                    |
| `test_solver_options.py`                                         | Assembly, removal, impulses, event and label limits, captures, write failures | `make test`                                    |
| `test_impulse_recovery.py`                                       | Mass-metric projection, recovery budgets and restoration                      | `make test`                                    |
| `test_coarse_impulse.py`, `_coarse_fixture.py`                   | Sparse proposals, warm starts, invalid replies and physical constraints       | `make test`                                    |
| `test_coarse_allocation.py`                                      | Slurm and cgroup limits, rank workspace budgets and node memory reporting     | `make test`                                    |
| `test_distortion_impulse.py`                                     | Point and corner stretch limits, impulse work and whole-cell retry            | `make test`                                    |
| `test_regncontrol_bindings.py`                                   | Geometric bounds, corner forces and workspace validation                      | `make test`                                    |
| `test_exact_witness.py`                                          | HEX8 Jacobian bounds, subdivision, violation points and unresolved cells      | `make test`                                    |
| `test_contact_cycle.py`                                          | Contact onset, separation, re-engagement, rejection and removal work          | `make test`                                    |
| `test_contact_bindings.py`                                       | Force balance, friction transport, damping work and invalid inputs            | `make test`                                    |
| `test_contact_membership.py`                                     | Point classification in tetrahedra, wedges, warped and collapsed hexahedra    | `make test`                                    |
| `test_contact_selection.py`, `_contact_fixture.py`               | Face changes, reverse selection records, excluded surfaces and rollback       | `make test`                                    |
| `test_surface_features.py`, `test_reverse_selection.py`          | Surface features, cell orientation and reverse nearest-face queries           | `make test`                                    |
| `test_native_protocol.py`                                        | MPI owner routes, controller state, certificates and recovery on one rank     | `make test`                                    |
| `test_contact_remap.py`                                          | Face renumbering, history transfer and stored energy on removal               | `make test`                                    |
| `test_contact_derivatives.py`                                    | Analytical force derivatives at face interiors, edges and corners             | `make test`                                    |
| `test_contact_rotation.py`                                       | Slip transport, spring rotation and derivative bounds on a loaded edge        | `make test`                                    |
| `test_geometric_damping.py`                                      | Affine velocity gradients, viscosity bounds, inactive and invalid points      | `make test`                                    |
| `test_rigid_contact.py`, `_rigid_fixture.py`                     | Rigid impulse, rotation, support reaction, work and rejected corrections      | `make test`                                    |
| `test_contact_state.py`, `test_patch_distance.py`                | History, contact work, surface distance bounds and reverse-search pruning     | `make test`                                    |
| `test_triangle_projection.py`                                    | Analytical face, edge and vertex projections, collapsed triangles and scaling | `make test`                                    |
| `test_point_energy.py`                                           | Stored energy, Johnson-Cook work, damage, inactive points and heat balance    | `make test`                                    |
| `test_numerical_fallbacks.py`                                    | Work, modal descent, native arithmetic checks and damped timestep bounds      | `make test`                                    |
| `test_constitutive_eigh.py`, `_material_fixture.py`              | Eigensolver spectra, batch agreement and shared material inputs               | `make test`                                    |
| `test_constitutive_bindings.py`                                  | Rotation, rate sensitivity, energy and thermal response at numerical limits   | `make test`                                    |
| `test_constitutive_increment.py`                                 | Rigid spin, velocity gradients, constitutive work and removed-cell accounting | `make test`                                    |
| `test_hypo_step.py`                                              | Fused stress updates, damage diagnostics, rollback and retry                  | `make test`                                    |
| `test_j2_fallback.py`                                            | Plastic return roots, convergence and invalid inputs                          | `make test`                                    |
| `test_multiplicative_workspace.py`                               | Plastic return, stress slopes, energy release, scratch ownership and rollback | `make test`                                    |
| `test_native_accelerators.py`, `test_native_build_tools.py`      | Sparse workers, integer interfaces, build layout, locks and CPU selection     | `make test`                                    |
| `test_tools.py`                                                  | Run inspection, plots, contact captures and native-thread result validation   | `make test`                                    |
| `test_fem_portability.py`                                        | Force, mass, Gmsh topology and METIS partitions                               | `make test`                                    |
| `test_mpi_startup.py`                                            | MPI resource checks and agreement on startup failures                         | `make test`, `make check-install-mpi`          |
| `test_reply_capacity.py`                                         | Reply team sizes, CPU pools and rank placement for lending                    | `make test`                                    |
| `test_native_lending.py`                                         | Shared-pool reuse across contact and constitutive work                        | `make check-lending`                           |
| `_mesh_fixture.py`, `_process_fixture.py`, `_feature_support.py` | Mesh fixtures, bounded process readiness and agreed comparisons               | Used by the cases; not independently collected |
| `conftest.py`                                                    | Kernel selection for contact tests and consistent functional test order       | Loaded by pytest                               |

## What the checks establish

- **Contact and rollback.** Two workers and a coordinator transfer loaded
  pairs in both directions. Ghost nodes must neither supply physical fields
  nor receive assembled forces. Tests check reply order, exact IDs, failure
  on one worker and incremental surfaces against a full rebuild. Retrying
  after publication must restore pairs and release energy once. Each rank
  records rollback and retry separately in its timing archive.
- **Damping and time steps.** Tests cover stiffness, reduced mass and wave
  transit at ordinary and extreme scales. After mass loss, they compare
  damped and undamped steps and check the rebuilt surface's mass history.
  Four pairs stay loaded during layer removal. A retry must use the rebuilt
  damping rows, including after invalid data from one worker.
- **Geometry and forces.** Tetrahedra, wedges and hexahedra exercise signed
  and physical volumes, normal extents and layer stiffness at extreme scales,
  with reversed and degenerate cases. Affine deformation of a unit cube gives
  known Cauchy and first Piola tractions. Doubling the last tetrahedron's
  volume exposes missing mass contributions at a batch boundary.
- **Materials.** Checks track temperature, stored and removed heat as cells
  become inactive. The strain probe keeps the original reference volume.
  Validity checks distinguish missing limits from observed crossings.
- **Distributed solves.** Three ranks split coupled constraints, reject
  inconsistent shared data and recover analytical velocities and impulses on
  retry. Lending checks use fixed histograms for delay percentiles and the
  50-region reporting threshold.
- **[Bushing loads](_feature_coupling.py).** Tests balance linear and angular
  impulses across a bonded interface and read the archive with `imppy.loads`.
  With four ranks, the bonded cells occupy separate workers and contribute
  mass at shared vertices.

When adding tests, keep collection in `test_features.py`. The plugin in
`conftest.py` sorts methods by name for consistent rank order. Check
hexahedral vertex ordering independently of the fixture. Initialize
DOLFINx before constructing meshes on MPI subgroups in portability tests.
