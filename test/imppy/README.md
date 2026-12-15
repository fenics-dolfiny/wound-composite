# Test coverage and selection

Run the checks from the repository root inside the prepared container.
See [Joint checks](../../docs/installation.md#joint-checks) for test
dependencies and CPU requirements. The tests verify installation, model
activation and numerical consistency. Physical validation requires experimental data.

For the installation and model checks, build the native modules first.

```bash
make native
make check-install
make check-install-mpi
make check-features
make check-features-mpi
```

Use `make test-core` to check the core and its three demos without an
IMPPY build. The [API example](../../demo/imppy/gmsh_dolfiny/contact_api.py)
runs in [the IMPPY driver tests](test_driver.py).

For the complete serial maintainer suite, including constitutive comparisons,
workspace ownership, build tools and worker lifetime:

```bash
make test
```

`make test` installs both packages, builds IMPPY and runs `test/core` and
`test/imppy` with pytest-xdist (`pytest -n auto`). pytest-xdist sizes
`-n auto` from the physical cores of the whole machine, not from a job
allocation. In a cluster allocation, set the worker count to the CPUs you were
given, for example
`PYTEST_XDIST_AUTO_NUM_WORKERS=$SLURM_CPUS_PER_TASK make test`; otherwise the
workers can exhaust the allocation's memory.

Allow four logical CPUs for tests that explicitly compare native thread counts.
Keep BLAS threads at one (`BLIS_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`); the Makefile targets set them. On a cluster, run all
Python commands on compute nodes. Platform-specific tests and tests requiring
MPI skip in a serial run.

Do not run the whole suite under MPI: worker-lifetime and build-tool cases
launch isolated child processes and are intended to run outside an MPI job.
Use the MPI targets above for distributed features. Under MPI every rank runs
its own pytest session, so never pass `-n` there; the MPI targets also turn
off pytest's cache (`-p no:cacheprovider`) so that ranks do not write it at
the same time. `make check-lending` separately checks contact and constitutive
core lending with three ranks, one pinned logical CPU each, and passive
OpenMP waiting. It compares the distributed performance report with live
native counters after the last constitutive update. Fixed histograms check
the delay percentiles and the 50-region reporting threshold independently
of run speed.

For Python statement coverage, use a writable environment with four CPUs available.

```bash
python -m pip install --group test
PYTEST_XDIST_AUTO_NUM_WORKERS=4 make coverage COVERAGE_REPORT=coverage.md
```

This runs the serial suite first, then the installation, feature and lending
checks on three Open MPI ranks each. A failed test or missing rank file stops
the run. After combining all ten data files, the target saves `.coverage`
and appends a Markdown report to the requested file. Coverage must reach
95% overall, 95% for `imppy` and 90% for `wound_composite`.
The report remains available if a threshold check fails.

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

Select a single file or method with standard pytest selection:

```bash
python -B -m pytest test/imppy/test_constitutive_increment.py -v
python -B -m pytest test/imppy/test_features.py -k test_finite_material_motion -v
```

Pytest collects test functions and `unittest.TestCase` classes. It reports
`subTest` blocks as pytest subtests.

On three ranks, two workers and a coordinator check live contact history
transfer, rejection, rollback and retry. The transport tests check that
ghost nodes never supply physical fields or receive assembled forces.
They also check reply order, exact integer IDs and recovery after a
single rank fails during a query. The surface tests remove layers of
a three-cell plate and compare incremental updates with a full rebuild in
both contact directions. A worker failure after surface publication checks
that rollback restores transferred pairs and retry releases energy once.
The tests compare reference and native transfers and check normal and
tangential energy separately.
The removal test checks that each rank's timing archive records the rollback
and retry separately at the same step.

The timestep tests compare damped and undamped contact after mass loss.
They check the rebuilt surface against its own mass history and retry a
rejected step after a single worker supplies invalid data.
Contact checks cover series stiffness, reduced mass and damped timestep
limits at ordinary and extreme scales, including each material's wave transit
time. A layered mesh keeps four contact pairs loaded during removal.
After rollback and retry, the next step must use the rebuilt damping rows.
Reference geometry checks compare signed and physical volumes, normal
extents and layer stiffness for tetrahedra, wedges and hexahedra. They
include extreme scales, reversed orientation and degenerate cells.

Material checks follow the temperature range, stored and removed heat,
and plastic strain as cells become inactive. The strain probe keeps the
original reference volume. Validity checks distinguish undeclared limits
from crossings within the accepted steps.

For the finite element operators, an affine deformation of the unit cube gives
known tractions for both Cauchy and first Piola stresses. The mass checks
include a tetrahedral batch whose last cell has twice the volume of the others
to detect missing rows at a chunk boundary.

The three-rank coarse projection check splits coupled constraints between
workers. It checks that all ranks reject inconsistent shared data and that
the retry recovers the analytical velocities and impulses.

The [bushing checks](_feature_coupling.py) compare linear and angular
impulses across a bonded interface and read the archive with `imppy.loads`.
Four ranks place the two bonded cells on separate workers in
the small fixture, exercising mass contributions at shared vertices.

`test_features.py` collects the topic classes once, and `conftest.py` sorts
their methods by name so ranks follow the same order. New `test_*` methods are
discovered automatically. Check hexahedral vertex ordering independently
of the mesh fixture. In the portability tests, initialize DOLFINx before
creating meshes on MPI subgroups.
