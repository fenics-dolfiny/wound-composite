"""Explicit central-difference solver on mixed HEX8/WEDGE6/TET4 meshes.

Basix supplies the element maps. Constitutive updates, contact,
constraints, timestep selection, removal and work are composed from their
runtime components.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, TextIO

import numpy as np
import numpy.typing as npt

from imppy.constitutive.energy import published
from imppy.fem.cells import CellActivity
from imppy.fem.checkpoint import StateCheckpoint
from imppy.fem.fields import NodalField
from imppy.fem.forces import ForceAssembler
from imppy.fem.mass import NodalMass
from imppy.fem.material import MaterialStateAdapter
from imppy.fem.operators import build_geometry
from imppy.fem.quadrature import integration_rules
from imppy.mpi import distributed as ds
from imppy.mpi.parallel import ParallelExecution
from imppy.regncontrol.distortion import DistortionControl, prepare_distortion_geometry
from imppy.regncontrol.work import BarrierField
from imppy.reporting import HistoryRow

if TYPE_CHECKING:
    from pathlib import Path

    from imppy.config import Config
    from imppy.contact.kernels import ContactKernels
    from imppy.fem.forces import ForceEvaluation
    from imppy.geometry.mesh import GmshMesh
    from imppy.regncontrol.runtime import EventKick
    from imppy.regncontrol.stability import TimestepSelection


def check_capabilities(cfg: Config, *, ranks: int = 1, mesh: GmshMesh | None = None) -> None:
    """Guard direct callers; build_config owns the model envelope."""
    from imppy.config_layout import validate_execution, validate_mesh

    validate_execution(cfg, ranks)
    validate_mesh(cfg, mesh)
    if cfg.model.var_order != 1:
        raise ValueError("the physical mixed mesh requires first-order displacement")
    if ranks > 1 and cfg.scenario.rigid_bullet:
        raise ValueError("the shared rigid-body/KIN runtime is serial")


class StopRequested(RuntimeError):
    """Agreed stop at a step boundary; the accepted state stays usable.

    code 1: SIGTERM received (process exit 143); code 2: wall-clock limit
    reached (exit 124).
    """

    REASONS: ClassVar[dict] = {1: ("SIGTERM received", 143), 2: ("wall-clock limit reached", 124)}

    def __init__(self, code: float) -> None:
        self.code = int(code)
        message, self.exit_code = self.REASONS.get(self.code, ("stop requested", 1))
        super().__init__(message)


class ExplicitSolver:
    """Couple nodal motion, material response, contact, distortion control.

    advance(target) accepts one interval, not the entire time to target.
    finish() closes endpoint work without advancing time; observation()
    reads the accepted summary. These methods are collective for a
    distributed mesh.

    The default failure handling restores the preceding state on an
    ordinary step or finish exception. A terminal run owner may instead
    select 'invalidate' to omit the outer rollback copy. A handled step or
    finish error then makes the solver permanently unusable. Admission
    errors and agreed stop requests leave the accepted state usable.
    Asynchronous interruptions are handled by the enclosing application,
    not this rollback.

    Native thread settings are shared per kernel family within this
    process; separate solver owners do not have isolated native thread
    budgets.
    """

    # Created by _initialize_fields_and_material with setattr: the solved
    # nodal fields and the previous-step copies (vector holders).
    displacement: NodalField
    velocity: NodalField
    previous_displacement: SimpleNamespace
    previous_velocity: SimpleNamespace

    def __init__(
        self,
        cfg: Config,
        mesh: GmshMesh,
        *,
        fixed_boundary: str | None = "clamp",
        initial_velocity: npt.NDArray[np.float64] | None = None,
        initial_velocity_expression: tuple[float, ...] | None = None,
        maximum_dt: float | None = None,
        contact: bool = True,
        output_directory: Path | None = None,
        monitor: TextIO | TextIO | None = None,
        failure_handling: str = "restore",
    ) -> None:
        """Build one coupled simulation on a prepared GmshMesh and Config.

        fixed_boundary names stationary physical boundary groups: a string
        separated by '|', an iterable of names, or None. initial_velocity
        is a finite local component-major array of length 3*local_vertices;
        alternatively initial_velocity_expression is a three-component UFL
        expression/tuple, or a cell-type-to-expression mapping. Coordinate
        callables are not accepted. Without either, scenario defaults
        initialize velocity. maximum_dt is an optional additional positive
        ceiling. contact=False constructs the inactive contact owner.

        output_directory belongs to optional output/capture, and monitor is
        a writable diagnostic stream (stderr by default). failure_handling
        is 'restore' for a restorable library advance or 'invalidate' for
        fail-stop execution without its outer rollback copy. All ranks must
        construct with matching configuration, boundary names and mode
        selections.
        """
        self.cfg, self.mesh = cfg, mesh
        self.parallel = ParallelExecution(mesh)
        self.comm = mesh.comm if mesh.comm.size > 1 else None
        boundaries, initial_values = self._validate_setup(
            fixed_boundary,
            initial_velocity,
            initial_velocity_expression,
            maximum_dt,
            contact,
            failure_handling,
        )
        self.monitor = sys.stderr if monitor is None else monitor
        contact_kernels = self._initialize_fields_and_material(
            boundaries, initial_values, initial_velocity_expression
        )
        self._initialize_controls_and_contact(contact_kernels, contact, output_directory)
        self._initialize_time_and_work()
        self._initialize_dynamics_and_removal()
        self._accept_initial_state()

    def _validate_setup(
        self,
        fixed_boundary: str | None,
        initial_velocity: npt.ArrayLike | None,
        initial_velocity_expression: tuple[float, ...] | None,
        maximum_dt: float | None,
        contact: bool,
        failure_handling: str,
    ) -> tuple[tuple[str, ...], npt.NDArray[np.float64] | None]:
        """Validate local arguments and agree construction identity."""
        cfg, mesh = self.cfg, self.mesh
        # Public low-level callers may supply rank-local initial arrays.
        # Agree their admission before any later mass, material or contact
        # collective.
        with ds.collective_phase(self.comm, "portable driver setup admission"):
            check_capabilities(cfg, ranks=mesh.comm.size, mesh=mesh)
            if not isinstance(failure_handling, str) or failure_handling not in (
                "restore",
                "invalidate",
            ):
                raise ValueError("failure_handling must be restore or invalidate")
            self._failure_handling = failure_handling
            self._terminal_failure: dict[str, float | str | tuple[str, ...] | None] | None
            self._terminal_attempt: tuple[float, int] | None
            self._terminal_failure = self._terminal_attempt = None
            if (
                self.comm is not None
                and cfg.parallel.partition == "gp"
                and mesh.partition_info["method"] != "metis-gp"
            ):
                raise ValueError("GP partition requires constructing GmshMesh with cfg=cfg")
            self.maximum_dt = math.inf if maximum_dt is None else float(maximum_dt)
            if self.maximum_dt <= 0.0 or math.isnan(self.maximum_dt):
                raise ValueError("maximum timestep must be positive")
            if initial_velocity is not None and initial_velocity_expression is not None:
                raise ValueError("choose nodal initial velocity or an initial expression")
            initial_values = (
                None if initial_velocity is None else np.asarray(initial_velocity, dtype=float)
            )
            if initial_values is not None and (
                initial_values.shape != (3 * len(mesh.vertex_ids),)
                or not np.all(np.isfinite(initial_values))
            ):
                raise ValueError("initial velocity must be a finite local component-major vector")
            boundaries = (
                ()
                if fixed_boundary is None
                else tuple(fixed_boundary.split("|"))
                if isinstance(fixed_boundary, str)
                else tuple(fixed_boundary)
            )
            if any(not isinstance(name, str) or not name for name in boundaries):
                raise ValueError("fixed boundaries must be named physical groups")
            import hashlib
            import json

            from imppy.config import resolved_config_dict

            config_identity = hashlib.sha256(
                json.dumps(resolved_config_dict(cfg), sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            mode = (
                2
                if initial_velocity_expression is not None
                else 1
                if initial_values is not None
                else 0
            )
            setup_identity = (
                config_identity,
                mode,
                bool(contact),
                boundaries,
                self.maximum_dt,
                failure_handling,
            )
        if self.comm is not None:
            identities = self.comm.allgather(setup_identity)
            ds.COMMUNICATION.mpi["allgather"] += 1
            if any(item != identities[0] for item in identities):
                raise ValueError(
                    "driver configuration and initial-condition mode must agree on every rank"
                )
        return boundaries, initial_values

    def _initialize_fields_and_material(
        self,
        boundaries: tuple[str, ...],
        initial_values: npt.NDArray[np.float64] | None,
        initial_velocity_expression: tuple[float, ...] | None,
    ) -> ContactKernels:
        """Build geometry, constrained mass and material; set velocity."""
        from imppy.contact.kernels import select_contact_kernels
        from imppy.regncontrol.kernels import select_regncontrol_kernels

        cfg, mesh = self.cfg, self.mesh
        for name in ("displacement", "velocity"):
            setattr(self, name, NodalField(mesh, name=name))
        for name in ("previous_displacement", "previous_velocity"):
            setattr(self, name, SimpleNamespace(vec=self.parallel.vector()))
        with ds.collective_phase(self.comm, "portable reference geometry"):
            self._publish_endpoint = self.parallel.prepare_pair_publication(
                self.displacement.vec.NumPy(), self.velocity.vec.NumPy()
            )
            rules = integration_rules(mesh.batches, cfg.model.irs_order)
            geometry = build_geometry(
                mesh.coordinates, mesh.batches, rules, uniform_gradient=cfg.model.irs_order == 0
            )
            names = {
                tag: name
                for name, (dimension, tag) in mesh.physical_groups.items()
                if dimension == 3
            }
            tags = np.concatenate([b.material_tags for b in mesh.batches])
            self.cell_ids = np.concatenate([b.global_cell_ids for b in mesh.batches])
            body_by_material = cfg.body_by_material
            unknown = {
                names.get(int(tag), "<unnamed tag " + str(int(tag)) + ">")
                for tag in tags
                if names.get(int(tag)) not in body_by_material
            }
            if unknown:
                raise ValueError(
                    "mesh volume groups are unsupported: "
                    + ", ".join(sorted(unknown))
                    + "; expected "
                    + ", ".join(body_by_material)
                )
            self.bodies = np.asarray(
                [body_by_material[names[int(t)]] for t in tags], dtype=np.int32
            )
            self.geometry = prepare_distortion_geometry(cfg, geometry, self.bodies)
        self.cells = CellActivity.build(cfg, self.geometry, mesh=mesh)
        self.free = np.ones(3 * self.geometry.n_vertices, dtype=bool)
        if boundaries:
            for name in boundaries:
                nodes = mesh.boundary_nodes(name)
                for component in range(3):
                    self.free[nodes + component * self.geometry.n_vertices] = False
        self.mass = NodalMass.build(cfg, mesh, self.geometry, self.bodies, self.free)
        self.inverse = self.mass.inverse
        # These selectors own their collective startup agreement
        # themselves.
        self.regularization = select_regncontrol_kernels(cfg, comm=self.comm)
        contact_kernels = select_contact_kernels(cfg, comm=self.comm)
        self.material = MaterialStateAdapter.build(
            cfg,
            self.geometry,
            self.bodies,
            displacement=self.displacement,
            velocity=self.velocity,
            comm=self.comm,
            cells=self.cells,
        )
        if initial_velocity_expression is not None:
            expressions = (
                initial_velocity_expression
                if isinstance(initial_velocity_expression, Mapping)
                else {kind: initial_velocity_expression for kind in mesh.submeshes}
            )
            self.velocity.interpolate(expressions)
        elif initial_values is not None:
            self.velocity.vec.NumPy()[:] = initial_values
        else:
            with ds.collective_phase(self.comm, "projectile initial velocity"):
                self._initial_projectile_velocity()
        self.velocity.vec.NumPy()[~self.free] = 0.0
        self.parallel.publish(self.velocity.vec.NumPy())
        return contact_kernels

    def _initialize_controls_and_contact(
        self, contact_kernels: ContactKernels, contact: bool, output_directory: Path | None
    ) -> None:
        """Prepare MPI mechanics, force/control owners and contact."""
        from imppy.contact.contact import build_contact, build_inactive_contact
        from imppy.fem.admissibility import CellAdmissibility
        from imppy.fem.topology import certificate_cells

        cfg, mesh = self.cfg, self.mesh
        self.mechanics = None
        if self.comm is not None:
            self.parallel.prepare_partitions(
                cfg, contact=contact, colour_elements=cfg.distortion.dc_cell
            )
            partition = self.parallel.partition
            with ds.collective_phase(self.comm, "mechanics ownership"):
                if partition is None or self.mass.owned is None:
                    raise RuntimeError(
                        "distributed mechanics requires partition and mass ownership"
                    )
            self.mechanics = self.parallel.mechanics(
                self.velocity.vec,
                self.mass.owned,
                coarse_identity=(
                    partition.vertex_ids,
                    partition.vertex_owners,
                    partition.global_vertices,
                ),
            )
        with ds.collective_phase(self.comm, "portable force and control setup"):
            self.cell_guard = CellAdmissibility.from_connectivity(
                mesh.coordinates,
                certificate_cells(mesh.batches),
                contact_kernels,
                cfg.limits.cell_jacobian_min,
                element_ids=self.cell_ids,
                max_depth=cfg.limits.cell_jacobian_max_depth,
                exact_positive=self.regularization.exact_cell_positive,
            )
            self.forces = ForceAssembler.build(
                cfg, self.material, mechanics=self.mechanics, kernels=self.regularization
            )
            self.distortion = DistortionControl.build(
                cfg,
                self.material,
                self.mass,
                mechanics=self.mechanics,
                cell_guard=self.cell_guard,
                kernels=self.regularization,
            )
        # DOLFINx form/JIT construction has its own collective lifecycle.
        # Enter it only after every rank admitted its local force/control
        # owners.
        self.forces.prepare_assembly()
        self.contact = (
            build_contact(
                cfg,
                mesh,
                self.displacement,
                self.velocity,
                self.cells,
                self.mass.array,
                self.material.runtime.energy_transfers,
                parallel=self.parallel,
                kernels=contact_kernels,
                output_directory=output_directory,
            )
            if contact
            else build_inactive_contact(
                cfg,
                mesh,
                self.displacement,
                self.velocity,
                self.cells,
                self.mass.array,
                self.material.runtime.energy_transfers,
            )
        )

    def _initialize_time_and_work(self) -> None:
        """Set initial energy, work accounts, timestep, stability state."""
        from imppy.regncontrol.distortion_control import CornerForceState
        from imppy.regncontrol.rigid import RigidConstraintState
        from imppy.regncontrol.runtime import StabilityRuntime, StabilityState
        from imppy.regncontrol.stability import DtState, ReferenceWaveBound
        from imppy.regncontrol.work import DeferredWork

        cfg = self.cfg
        contact_runtime = self.contact.runtime
        self.time, self.remainder, self.step, self.previous_dt = 0.0, 0.0, 0, 0.0
        self.initial_energy = 0.5 * self.parallel.owned_dot(
            self.mass.array, self.velocity.vec.NumPy() ** 2
        )
        contact_runtime.initial_energy = self.initial_energy
        dc, corner_force = self.distortion.dc, self.distortion.corner_force
        self._zero = self.parallel.vector()
        self._corner_force = (
            corner_force
            if corner_force is not None
            else CornerForceState(
                knode=np.zeros(self.geometry.n_vertices),
                stats=CornerForceState.initial_stats(),
                force=self._zero,
                array=self._zero.NumPy(),
            )
        )
        self.rigid_constraint_state = RigidConstraintState(planes=contact_runtime.state.kin_planes)
        self.work = DeferredWork.build(
            self.velocity.vec,
            energy_transfers=self.material.runtime.energy_transfers,
            corner_force_stats=self._corner_force.stats,
            dc_pending=dc.pending_work_cross_terms,
            kc_pending=self.rigid_constraint_state.cross_term,
            comm=self.comm,
        )
        self.work.material_hg_work_corr = self.material.runtime.material_hg_work_corr
        minimum_vertex_distance = self._minimum_length()
        wave_length = (
            self._minimum_length(deformable_only=True)
            if cfg.scenario.rigid_bullet
            else minimum_vertex_distance
        )
        wave_speed = (
            cfg.properties.plate.c_wave if cfg.scenario.rigid_bullet else cfg.properties.c_wave
        )
        reference_wave_dt = cfg.time.cfl_safety * wave_length / wave_speed
        reference_wave_bound = ReferenceWaveBound.build(
            cfg,
            self.material.layout,
            self.geometry,
            self.material.runtime.weights,
            self.mass,
            self.regularization,
            reference_wave_dt,
        )
        self.initial_dt = min(
            reference_wave_bound.timestep, self.contact.startup_dt, self.maximum_dt
        )
        self.dt_floor = self.initial_dt * cfg.time.dt_min_factor
        if not math.isfinite(self.initial_dt) or self.initial_dt <= 0.0:
            raise ValueError("no finite positive initial timestep")
        timestep_state = DtState([1e9], [None])
        timestep_state.reference_wave[0] = reference_wave_bound
        self.stability = StabilityRuntime(
            self.material.runtime,
            self.mass,
            dc,
            timestep_state,
            self.material.points,
            StabilityState(),
            self.distortion.fields,
            self.distortion.kappa,
            self.mechanics,
            self.regularization,
            contact_runtime.transitions,
            self._corner_force,
            contact_runtime.state,
            contact_runtime.engine,
            self.contact.physical_force,
            minimum_vertex_distance,
            reference_wave_bound.timestep,
            self.contact.startup_dt,
            self.dt_floor,
            damping=self.forces,
            return_maximum=self.maximum_dt,
        )
        if self.forces.hourglass is not None and self.forces.hourglass.mode in (
            "physical",
            "material",
        ):
            self.stability.extra_element_rows[0] = self.forces.hourglass_rows
        self.stability.initialize_accuracy_budget(self.initial_energy)

    def _initialize_dynamics_and_removal(self) -> None:
        """Connect nodal/rigid dynamics, transactions and step storage."""
        from imppy.fem.runtime import ElementMeasures
        from imppy.fem.transactions import CellTransactions, TransactionOutput, TransactionState
        from imppy.regncontrol.rigid import RigidRuntime
        from imppy.regncontrol.runtime import DynamicsScratch, NodalDynamics

        cfg, mesh = self.cfg, self.mesh
        contact_runtime, dc = self.contact.runtime, self.distortion.dc
        self.measures = ElementMeasures(
            cfg,
            mesh,
            None,
            self.displacement,
            None,
            self.geometry.volumes,
            self.material.runtime.kinematics,
            self.material.layout,
            self.material.runtime.weights,
            self.cells,
            self.material.runtime.kernels,
            self.comm,
        )
        dynamics_scratch = DynamicsScratch(
            velocity=self.velocity.vec, acceleration=self.parallel.vector()
        )
        self.dynamics = NodalDynamics(
            cfg, self.mass, self, dynamics_scratch, None, self.regularization
        )
        plate_nodes = self._body_nodes(0)
        self.rigid = RigidRuntime.build(
            cfg,
            nodal_mass=self.mass,
            displacement=self.displacement,
            indices=self.mass.bullet_vertices,
            reference=mesh.coordinates,
            plate_indices=plate_nodes,
            plate_reference=mesh.coordinates[plate_nodes],
            n_vertices=self.geometry.n_vertices,
            contact_length=contact_runtime.setup.h_contact,
            handover_depth=contact_runtime.setup.d_kin,
            energy_transfers=self.material.runtime.energy_transfers,
            state=self.rigid_constraint_state,
            pgs_fail=dc.pgs_fail,
            pgs_forensic=dc.pgs_forensic,
        )
        removal_dynamics = (
            self.dynamics
            if (
                contact_runtime.supports_topology_split()
                and cfg.limits.orphan_node_policy == "retain"
                and not cfg.distortion.enable_dc
                and not cfg.distortion.corner_force
                and self.forces.hourglass is None
                and self.rigid is None
            )
            else None
        )
        self.transactions = CellTransactions(
            self.material.runtime,
            self.mass,
            self.stability,
            contact_runtime,
            self.measures,
            self.velocity.vec,
            TransactionState(),
            TransactionOutput(self.monitor),
            distortion=self.distortion.runtime,
            work=self.work,
            mechanics=removal_dynamics,
            prepare_endpoint=self._capture_endpoint if removal_dynamics is not None else None,
            cauchy_stress=self.material.cauchy_stress,
        )
        self.material.material_transaction = self.transactions
        contact_runtime.event_sink = self.transactions.output.comment
        self._internal, self._rhs, self._increment = (self.parallel.vector() for _ in range(3))
        self._strain_rate_viscosity = (
            self.parallel.vector() if cfg.regularization.enable_strain_rate_viscosity else None
        )
        self._hourglass = self.parallel.vector() if self.forces.hourglass is not None else None
        self._barrier = self.parallel.vector() if cfg.distortion.enable_dc else None
        self.contact_diag = dict(contact_runtime.accounting.last_diag)
        self.contact_sample_time: float | None = None
        self.current_dt, self.stable_dt, self.finished = self.initial_dt, self.initial_dt, False
        # A caller sets a StopRequested code; ranks agree on it at the next
        # step admission.
        self.stop_request = [0.0]
        self.last_selection: TimestepSelection | None
        self.last_channels: dict[str, Any] | None
        self.last_selection = self.last_channels = None
        self.contact_work = self.contact_work_max = 0.0

    def _accept_initial_state(self) -> None:
        """Bind lending and publish the stress-free zero-time state."""
        from imppy.reporting.runtime import MomentumAccount
        from imppy.reporting.validity import ValidityHistory

        cfg = self.cfg
        if (
            self.comm is not None
            and cfg.parallel.constitutive_core_lending == "lend"
            and self.material.runtime._hypo_step_model_enabled()
        ):
            from imppy.contact.distributed.native import setup_lending_window

            self.material.runtime.bind_lending_window(setup_lending_window(cfg, self.comm))
        self.material.runtime.prepare_kinematics(self.velocity.vec)
        # Build() already provides the stress-free material history.
        # Preparing initial forces must not integrate a fictitious positive
        # time interval. Keep the zero-interval commit for removal-energy
        # snapshots.
        self.transactions.commit_initial_state(step=0, time=0.0)
        self.material.runtime.accept_kinematics(self.velocity.vec, commit_material=True)
        self.work.strain_energy_prev = self.material.energy_total()
        self.validity = ValidityHistory(
            self.material.runtime, self.material.runtime.kernels, element_ids=self.cell_ids
        )
        self.stability.update_metrics(
            dt_step=self.initial_dt, time=0.0, residual=self.work.residual()
        )
        self.stability.commit_rotation()
        self.momentum = MomentumAccount.build(self.mass, self.velocity.vec.NumPy())
        self.displacement.push_functions(publish=False)
        self.velocity.push_functions(publish=False)

    @property
    def internal(self) -> npt.NDArray[np.float64]:
        """Return local internal nodal forces, component-major [N]."""
        return self._internal.NumPy()

    def contact_impulse_z(self) -> float:
        """Return the accepted projectile contact impulse, collectively."""
        return float(self.parallel.global_sum(self.momentum.contact[2]))

    def _body_nodes(self, body: int, *, instance: int | None = None) -> npt.NDArray[np.int64]:
        """Return unique local body nodes, optionally of one projectile.

        body is 0 for target material and 1 for projectile material.
        Returned indices address local vertex arrays, including any ghost
        vertices. Mark valid connectivity in bounded chunks; padding never
        selects a node. The local-node mask replaces per-cell slices and a
        global sort.
        """
        selected = self.bodies == body
        if instance is not None:
            selected &= self.mesh.instance_ids == instance
        cells = np.flatnonzero(selected)
        if not len(cells):
            return np.empty(0, dtype=np.int64)
        nodes = np.zeros(self.geometry.n_vertices, dtype=bool)
        columns = np.arange(self.geometry.elverts.shape[1])
        for start in range(0, len(cells), 32768):
            chunk = cells[start : start + 32768]
            vertices = self.geometry.elverts[chunk]
            valid = columns[None, :] < self.geometry.nvert[chunk, None]
            nodes[vertices[valid]] = True
        return np.flatnonzero(nodes).astype(self.geometry.elverts.dtype, copy=False)

    def _initial_projectile_velocity(self) -> None:
        count = self.cfg.projectile.count
        instance_ids = getattr(self.mesh, "instance_ids", None)
        if count > 1 and (
            instance_ids is None
            or np.any((self.bodies == 1) & ((instance_ids < 0) | (instance_ids >= count)))
        ):
            raise ValueError(
                "multiple projectiles require an instance label on every projectile cell"
            )
        for instance in range(count):
            nodes = self._body_nodes(1, instance=instance if count > 1 else None)
            axis = (
                self.cfg.mesh.bullet_axis_dir
                if count == 1
                else self.cfg.geometry.bullets_zones[instance].axis_dir
            )
            direction = np.asarray(axis, dtype=float)
            self.velocity.values[:, nodes] = (
                self.cfg.scenario.v_bullet * direction / np.linalg.norm(direction)
            )[:, None]

    def _minimum_length(self, *, deformable_only: bool = False) -> float:
        """Return the shortest vertex-pair distance, in bounded batches."""
        shortest = math.inf
        for width in np.unique(self.geometry.nvert):
            cells = np.flatnonzero(self.geometry.nvert == width)
            if deformable_only:
                cells = cells[self.bodies[cells] != 1]
            diagonal = np.arange(width)
            for start in range(0, len(cells), 1024):
                vertices = self.geometry.elverts[cells[start : start + 1024], :width]
                x = self.mesh.coordinates[vertices]
                distance = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1)
                distance[:, diagonal, diagonal] = math.inf
                # Match scalar min's treatment of a nonfinite cell while
                # retaining the valid minima of other cells in the batch.
                shortest = float(np.fmin.reduce(distance.min(axis=(1, 2)), initial=shortest))
        return float(self.parallel.global_min(shortest))

    def _assemble(self, dt: float) -> ForceEvaluation:
        """Assemble internal, viscous, hourglass and barrier forces."""
        with ds.collective_phase(self.comm, "portable force assembly"):
            evaluation = self.forces.evaluate(dt, step=self.step, time=self.time)
            barrier = self.distortion.barrier_force() if self._barrier is not None else None
        for vector, values in (
            (self._internal, evaluation.internal),
            (self._strain_rate_viscosity, evaluation.strain_rate_viscosity),
            (self._hourglass, evaluation.hourglass),
            (self._barrier, barrier),
        ):
            if vector is not None:
                vector.NumPy()[:] = values
                ds.cumulate_partials(vector)
        return evaluation

    def _capture_endpoint(
        self,
        *,
        step: int,
        time: float,
        dt: float,
        contact_rows: tuple[npt.NDArray[np.float64], ...] | None = None,
    ) -> EventKick:
        existing = self.dynamics.event_for(step=step, time=time, dt_previous=dt)
        if existing is not None:
            return existing
        self.material.runtime.accept_kinematics(self.velocity.vec)
        evaluation = self._assemble(0.0)
        force = self.contact.physical_force
        rhs = force.NumPy() - self.internal
        if self._strain_rate_viscosity is not None:
            rhs += self._strain_rate_viscosity.NumPy()
        rows = self.stability.old_inventory_rows(
            dt_step=dt,
            contact_rows=(
                contact_rows
                if contact_rows is not None
                else (self.contact_diag.get("knode_acc"), self.contact_diag.get("cnode_acc"))
            ),
        )
        event = self.dynamics.stage_event(
            rhs,
            force,
            step=step,
            time=time,
            dt=dt,
            force_channels=(force, self._internal, self._strain_rate_viscosity),
            old_rows=rows,
        )
        self.work.stage_event_force(self._internal, bulk=evaluation.bulk_power or 0.0)
        return event

    def _checkpoint(self) -> StateCheckpoint:
        """Save fields and work accounts in rollback dependency order.

        Material/contact snapshots share the cell-transaction snapshot.
        Parallel-vector status and FEniCSx field mirrors are retained.
        """
        checkpoint = StateCheckpoint()
        transaction_snapshot = checkpoint.owner(self.transactions)
        checkpoint.owner(
            self.material, _transaction_beforeimage=(self.transactions, transaction_snapshot)
        )
        checkpoint.owner(self.contact, transaction=transaction_snapshot)
        checkpoint.owner(self.forces)
        checkpoint.owner(self.distortion)
        checkpoint.record(
            self.work,
            omit=(
                "energy_transfers",
                "corner_force_stats",
                "dc_pending",
                "kc_pending",
                "comm",
                "material_hg_work_corr",
            ),
        )
        checkpoint.record(self.momentum, omit=("mass",))
        checkpoint.record(self.stability.state)
        checkpoint.record(self.stability.dt)
        checkpoint.record(self.rigid_constraint_state)
        checkpoint.attributes(self.dynamics, "event")
        checkpoint.attributes(self.stability, "regrowth", deep=("regrowth",), recopy=("regrowth",))
        checkpoint.attribute_buffer(self.dynamics.scratch, "acceleration")
        checkpoint.attributes(
            self,
            "current_dt",
            "stable_dt",
            "contact_diag",
            "contact_sample_time",
            deep=("contact_diag",),
        )
        checkpoint.record(self.validity, omit=("material", "kernels"))
        checkpoint.attributes(
            self,
            "contact_work",
            "contact_work_max",
            "time",
            "remainder",
            "step",
            "previous_dt",
            "finished",
            "last_selection",
            "last_channels",
            deep=("last_channels",),
        )
        for vector in (
            self.previous_displacement.vec,
            self.previous_velocity.vec,
            self._internal,
            self._rhs,
            self._increment,
            self._strain_rate_viscosity,
            self._hourglass,
            self._barrier,
        ):
            checkpoint.vector(vector)
        for nodal_field in (self.displacement, self.velocity):
            for group in nodal_field.functions.values():
                for function in group:
                    checkpoint.array(function.x.array)
        return checkpoint

    def _restore(self, saved: StateCheckpoint) -> None:
        saved.restore()

    @property
    def failure_handling(self) -> str:
        return self._failure_handling

    @property
    def terminal_failure(self) -> dict[str, float | str | tuple[str, ...] | None] | None:
        """Return accepted-clock provenance and cached refusal facts."""
        return None if self._terminal_failure is None else dict(self._terminal_failure)

    def _require_usable(self) -> None:
        if self._terminal_failure is not None:
            raise RuntimeError(
                "terminal solver failed; its live state is unavailable and cannot be continued"
            )

    def _invalidate_terminal(self, operation: str, accepted: tuple[float, int, float]) -> None:
        attempt = self._terminal_attempt
        self._terminal_failure = dict(
            operation=operation,
            accepted_time=float(accepted[0]),
            accepted_step=int(accepted[1]),
            accepted_dt=float(accepted[2]),
            attempted_time=None if attempt is None else float(attempt[0]),
            attempted_step=None if attempt is None else int(attempt[1]),
            state_committed=False,
            state_available=False,
        )
        # These are existing finite/string solve facts, read before
        # invalidation; no live material arrays, MPI, or new per-increment
        # instrumentation.
        forensic = getattr(
            getattr(getattr(self, "distortion", None), "dc", None), "pgs_forensic", None
        )
        if forensic is not None and forensic[0] is not None:
            self._terminal_failure["constraint_failure"] = tuple(map(str, forensic[0]))

    def advance(self, target: float) -> float:
        """Advance one interval toward the target and return its duration.

        Supply a finite target later than the accepted clock. The last
        interval may be clipped, so use a fixed target for the entire loop.
        On MPI, every rank calls this method with the same target. An
        agreed stop request raises StopRequested before stepping and leaves
        the accepted solver usable. On a step error,
        failure_handling='restore' restores the accepted state in memory;
        'invalidate' makes the live state unavailable. Diagnostic writes
        from the attempt can remain.
        """
        # A terminal failure is already agreed across ranks. Refuse
        # locally, just as finish() and observation() do.
        self._require_usable()
        from imppy.regncontrol.clock import advance_time

        terminal = self._failure_handling == "invalidate"
        # Admission failures leave the accepted solver usable in either
        # mode.
        with ds.collective_phase(self.comm, "advance admission", max_count=3) as targets:
            if self.finished:
                raise RuntimeError("cannot advance after terminal closure")
            target = float(target)
            if not math.isfinite(target):
                raise ValueError("target must be finite")
            remaining = math.fsum((target, -self.time, -self.remainder))
            if not math.isfinite(remaining) or remaining <= 0.0:
                raise ValueError(
                    "target must be after accepted physical time with a finite interval"
                )
            targets[:] = target, -target, float(self.stop_request[0])
            if not terminal:
                saved = self._checkpoint()
        if targets[0] != -targets[1]:
            raise ValueError("advance target differs across ranks")
        if targets[2] > 0.0:
            raise StopRequested(targets[2])
        if terminal:
            accepted = (self.time, self.step, self.previous_dt)
            self._terminal_attempt = None
            try:
                # Inner owners retain their existing matched MPI phases.
                # Agree the final local publication too before any caller
                # can publish accepted output or enter terminal cleanup.
                with ds.collective_phase(self.comm, "terminal advance"):
                    result = self._advance(remaining, advance_time)
                return result
            except Exception:
                self._invalidate_terminal("advance", accepted)
                raise
        try:
            with ds.collective_phase(self.comm, "atomic advance"):
                result = self._advance(remaining, advance_time)
            return result
        except Exception:
            with ds.collective_phase(self.comm, "atomic advance restore"):
                self._restore(saved)
            raise

    def _advance(self, remaining: float, advance_time: Callable[..., Any]) -> float:
        """Run one trial increment; advance() owns failure handling."""
        cfg, material_runtime, contact_runtime = (
            self.cfg,
            self.material.runtime,
            self.contact.runtime,
        )
        self.previous_displacement.vec.data = self.displacement.vec
        self.previous_velocity.vec.data = self.velocity.vec
        if self.stability.dt.budget_exhausted[0]:
            raise RuntimeError("work residual limit reached")
        selected, stable = self.stability.select(
            min(self.current_dt, self.maximum_dt),
            minJ_now=self.measures.minimum(step=self.step),
            dt_prev=self.previous_dt,
            contact_diag=self.contact_diag,
            refresh_corner_force=self.distortion.corner_force_rows,
            event=self.dynamics.event,
        )
        if selected < self.dt_floor:
            raise RuntimeError("derived timestep is below the configured floor")
        dt = min(float(selected), remaining)
        evaluation = self._assemble(self.previous_dt)
        corner_force_residual = None
        if cfg.distortion.corner_force and cfg.distortion.dc_mode == "impulse":
            corner_force_residual = (self._corner_force.stats["dL_resid"], dt)
            self.distortion.evaluate_corner_force(
                dt, step=self.step, time=self.time, monitor=self.monitor
            )
        self._complete_previous_work(evaluation)
        self.contact_diag = self.contact.evaluate(
            dt,
            step=self.step,
            time=self.time,
            do_viz=bool(
                cfg.output.vtk and (self.step % cfg.output.mon_every == 0 or dt == remaining)
            ),
        )
        self.contact_sample_time = self.time
        contact_diagnostics = self.contact_diag
        dt, stable, live_channels = self._limit_live_increment(dt, stable, contact_diagnostics)
        self._rhs.NumPy()[:] = contact_runtime.force.NumPy() - self.internal
        for vector in (self._strain_rate_viscosity, self._hourglass, self._barrier):
            if vector is not None:
                self._rhs.NumPy()[:] += vector.NumPy()
        if cfg.distortion.corner_force:
            self._rhs.NumPy()[:] += self._corner_force.array
        effective_internal = self.internal - contact_runtime.history_force.NumPy()
        if cfg.distortion.corner_force:
            effective_internal = effective_internal - self._corner_force.array
        channels = tuple(a for a, _ in self._force_channels())
        endpoint, remainder = advance_time(self.time, dt, self.remainder)
        if self._failure_handling == "invalidate":
            self._terminal_attempt = (endpoint, self.step + 1)
        if corner_force_residual is not None and dt < corner_force_residual[1]:
            previous, offered = corner_force_residual
            self._corner_force.stats["dL_resid"] = previous + (
                self._corner_force.stats["dL_resid"] - previous
            ) * (dt / offered)
        checked_bound = self.stability.observe_constraints(
            dt_step=dt,
            dt_prev=self.previous_dt,
            contact_diag=contact_diagnostics,
            channels=live_channels,
            event=self.dynamics.event,
        )
        for channel, pending in (
            ("dc", self.distortion.dc.pending_work_cross_terms),
            ("kc", self.rigid_constraint_state.cross_term),
        ):
            if pending[0] is not None:
                self.work.complete_cross(channel, dt)
        # This closes the completed displacement before the prospective
        # kick.
        erosion = self.transactions.state.erosion
        removed = (
            material_runtime.trial.damage_stats["n_deleted"]
            + erosion["n_deleted_collapse"]
            + erosion["n_deleted_geometric"]
            + erosion["n_bullet_fold_eroded"]
        )
        contact_runtime.book_step(
            dt,
            step=self.step,
            time=self.time,
            initial_energy=self.initial_energy,
            n_deleted=int(removed),
            diag=contact_diagnostics,
        )
        numerical = self.forces.record_dissipation(dt, evaluation, bulk_power=self.work.bulk_level)
        velocity, displacement = self.velocity.vec.NumPy(), self.displacement.vec.NumPy()
        self.momentum.prepare(
            self._rhs.NumPy(),
            contact_runtime.force.NumPy(),
            dt_previous=self.previous_dt,
            dt=dt,
            force_channels=channels,
            event=self.dynamics.event,
        )
        self._rhs.NumPy()[~self.free] = 0.0
        self.dynamics.kick(
            self._rhs,
            self.inverse,
            dt_prev=self.previous_dt,
            dt_step=dt,
            admission=checked_bound if self.stability.regrowth is not None else None,
        )
        if self.rigid is not None:
            frame = self.rigid.project_velocity(
                velocity, incoming_velocity=self.previous_velocity.vec.NumPy()
            )
            self.rigid.apply_contact(
                frame,
                velocity,
                rhs_arr=self._rhs.NumPy(),
                internal_force=effective_internal,
                dt_step=dt,
                momentum=self.momentum,
            )
        self.distortion.apply_impulse(
            velocity,
            dt,
            effective_internal,
            self._rhs.NumPy(),
            step=self.step,
            time=self.time,
            monitor=self.monitor,
            momentum=self.momentum,
        )
        if self.rigid is not None and cfg.distortion.enable_dc_impulse:
            if not self.rigid.check_contact_velocity(frame, velocity, dt_step=dt):
                raise RuntimeError(
                    "post-DC KIN feasibility refused: " + str(self.rigid.pgs_forensic[0])
                )
        displacement[:] += dt * velocity
        displacement[~self.free] = 0.0
        if self.rigid is not None:
            self.rigid.project_pose(velocity, dt_step=dt)
        self._publish_endpoint()
        with ds.collective_phase(self.comm, "portable trial admissibility"):
            if self.distortion.dc.pgs_fail[0] is not None:
                raise RuntimeError(str(self.distortion.dc.pgs_fail[0]))
            bad = self.transactions.check_finite_fields(self.step, endpoint, report=False)
            if bad is not None:
                raise FloatingPointError(str(bad))
            failure = self.transactions.stage_cell_trial(self.cell_guard)
            if failure is not None:
                raise RuntimeError("whole-cell trial refused: " + str(failure))
        self._increment.NumPy()[:] = displacement - self.previous_displacement.vec.NumPy()
        self.work.stage_interval(
            self._internal,
            self._increment,
            hourglass=self._hourglass
            if self.forces.hourglass is not None
            and self.forces.hourglass.mode in ("physical", "material")
            else None,
        )
        self.contact_work += self.forces.numerical.contact_increment(
            self.contact.physical_force,
            self._increment,
            None if self._barrier is None else BarrierField(self._barrier),
            state=self.distortion.dc,
            dt_step=dt,
            mesh_length=self.stability.mesh_length,
        )
        self.contact_work_max = max(self.contact_work_max, self.contact_work)
        local_max_eqp_increment, strain_energy = self._advance_material_state(dt, endpoint)
        self.work.accept_interval(strain_energy, numerical.bulk or 0.0)
        self.momentum.accept()
        if self.measures.minimum(step=self.step + 1) < cfg.limits.j_abort_min:
            raise RuntimeError("element-average determinant violates the configured collapse limit")
        self.stability.commit_step(
            dt,
            bound=checked_bound,
            dt_prev=self.previous_dt,
            accepted_interval_end=(self.step + 1, endpoint),
        )
        self.current_dt = self.stability.next_increment(
            selected,
            dt_step=dt,
            stable=stable,
            max_dep=float(self.parallel.global_max(local_max_eqp_increment)),
        )
        self.stable_dt = stable
        self.last_selection = self.stability.state.selection[0]
        self.last_channels = dict(
            self.stability.state.channels[0] or {},
            step=self.step,
            time=self.time,
            accepted_dt=dt,
            end_time_clipped=remaining < selected and dt == remaining,
        )
        self.time, self.remainder, self.previous_dt = endpoint, remainder, dt
        self.step += 1
        contact_runtime.accept_step()
        # A cell transaction may publish a new same-coordinate contact
        # endpoint after the live force call. Its booked observation owns
        # the resulting inventory; retaining the old call would report
        # deleted springs and stale storage at a terminal deletion.
        self.contact_diag = dict(contact_runtime.accounting.last_diag)
        self.contact.last = self.contact_diag
        endpoint_cache = contact_runtime._topology_endpoint
        if endpoint_cache is not None:
            self.contact_sample_time = endpoint_cache.time
        self.displacement.push_functions(publish=False)
        self.velocity.push_functions(publish=False)
        return dt

    def _complete_previous_work(self, evaluation: ForceEvaluation) -> None:
        """Close pending work with endpoint forces; record control work."""
        cfg, material_runtime = self.cfg, self.material.runtime
        pending_work = self.work.pending
        self.work.complete_previous(
            self._internal,
            self._corner_force.force,
            corner_force_enabled=cfg.distortion.corner_force,
            hourglass=self._hourglass
            if self.forces.hourglass is not None
            and self.forces.hourglass.mode in ("physical", "material")
            else None,
            bulk=evaluation.bulk_power,
            dt_previous=self.previous_dt,
        )
        if pending_work:
            self.work.record_residual(step=self.step, time=self.time)
        self.forces.record_physical_hourglass()
        if cfg.distortion.corner_force:
            from imppy.reporting.runtime import record_corner_force_observation

            record_corner_force_observation(
                enabled=True,
                stats=self._corner_force.stats,
                energy_transfers=material_runtime.energy_transfers,
                time=self.time,
                monitor=None,
            )

    def _limit_live_increment(
        self,
        dt: float,
        stable: float,
        contact_diagnostics: dict[str, float | npt.NDArray[np.float64]],
    ) -> tuple[float, float, tuple[float, ...] | None]:
        """Check the force-endpoint bound and retime contact if needed."""
        cfg, contact_runtime = self.cfg, self.contact.runtime
        live_channels = None
        if cfg.contact.kn_mode == "nodal":
            live_channels = self.stability.channel_bounds(
                contact_diagnostics.get("knode_acc"),
                cnode_acc=contact_diagnostics.get("cnode_acc"),
                require_contact=True,
                contact_diag=contact_diagnostics,
            )
            if self.rigid is not None:
                curvature = self.rigid.force_curvature_bound(*self._force_channels())
                if curvature > 0.0:
                    live_channels = (
                        np.nextafter(live_channels[0] + curvature, np.inf),
                        *live_channels[1:],
                    )
            bound = self.stability.live_step_cap(
                dt_prev=self.previous_dt,
                contact_diag=contact_diagnostics,
                channels=live_channels,
                event=self.dynamics.event,
            )
            final, usable = self.stability.finalize_increment(
                dt, bound.cap, self.dt_floor, retime_allowed=contact_runtime.supports_retiming()
            )
            if not usable:
                raise RuntimeError(
                    "fresh coupled material/contact/control timestep is unusable: "
                    f"proposed={dt:.17g}, live_cap={bound.cap:.17g}, "
                    f"floor={self.dt_floor:.17g}, lambda={bound.lambda_bound:.17g}, "
                    f"damping_rate={bound.damping_rate:.17g}"
                )
            if final < dt:
                contact_runtime.retime_evaluation(
                    contact_diagnostics, old_dt=dt, new_dt=final, step=self.step
                )
                dt, stable = self.stability.restrict_live_step(
                    dt, bound=bound, contact_diag=contact_diagnostics
                )
        return dt, stable, live_channels

    def _advance_material_state(self, dt: float, endpoint: float) -> tuple[float, ...]:
        """Return the local EQP increment maximum and global strain energy.

        EQP is equivalent plastic strain. Collapse checks use the minimum
        singular stretch of F and det(F). A staged deletion supplies
        survivor minima where available, with raw minima as fallback.
        """
        cfg, material_runtime = self.cfg, self.material.runtime
        material_runtime.prepare_kinematics(self.velocity.vec, defer_metric_copy=True)
        self.stability.update_metrics(
            dt_step=dt,
            time=self.time,
            residual=self.work.residual(),
            residual_dt=self.previous_dt or dt,
        )
        self.transactions.stage_collapse_trial()
        minimum_stretch, minimum_jacobian = self.transactions.collapse_check_minima()
        if minimum_jacobian < cfg.limits.j_gp_abort or minimum_stretch < cfg.limits.sigma_gp_abort:
            raise RuntimeError(
                "material trial violates the original GP collapse limits: "
                f"J={minimum_jacobian:.17g}, J_min={cfg.limits.j_gp_abort:.17g}; "
                f"sigma_min={minimum_stretch:.17g}, "
                f"sigma_min_limit={cfg.limits.sigma_gp_abort:.17g}"
            )
        self.validity.observe_geometry(
            self.material.points,
            step=self.step,
            time=self.time,
            dt_step=dt,
            endpoint_time=endpoint,
            monitor=self.monitor,
        )

        def material_checks() -> list[bool]:
            return self.transactions.verdict_lanes(
                constraint_failed=self.distortion.dc.pgs_fail[0] is not None,
                eqp_crossing=self.validity.eqp_crossing(material_runtime.jc.eqp_calib),
                step=self.step,
                time=endpoint,
            )

        local_max_eqp_increment, material_check_counts = material_runtime.update_with_verdict(
            dt, material_checks
        )
        material_status = self.transactions.verdict_from_counts(material_check_counts)
        if (
            material_status.nonfinite
            or material_status.constraint_failed
            or material_status.fields_bad
        ):
            raise RuntimeError(
                "constitutive trial refused: " + str(material_runtime.trial.nonfinite[0])
            )
        self.validity.observe_eqp_hit(
            material_status.eqp_crossing,
            step=self.step,
            time=self.time,
            dt_step=dt,
            endpoint_time=endpoint,
            monitor=self.monitor,
        )
        if not self.transactions.commit_constitutive_step(
            step=self.step, time=self.time, dt_step=dt, endpoint_time=endpoint
        ):
            raise RuntimeError(self.transactions.state.failed[0] or "material transaction refused")
        material_runtime.accept_kinematics(self.velocity.vec, commit_material=True)
        self.stability.commit_rotation()
        strain_energy = material_runtime.energy_total(self.transactions.take_committed_points())
        return local_max_eqp_increment, strain_energy

    def _force_channels(self) -> list[tuple[npt.NDArray[np.float64] | None, float]]:
        """Return force/coefficient pairs for momentum and dt bounds."""
        channels: list[tuple[npt.NDArray[np.float64] | None, float]] = [
            (self.contact.force, 1.0),
            (self.internal, -1.0),
        ]
        channels.extend(
            (None if v is None else v.NumPy(), 1.0)
            for v in (self._strain_rate_viscosity, self._hourglass, self._barrier)
        )
        if self.cfg.distortion.corner_force:
            channels.append((self._corner_force.array, 1.0))
        return channels

    def finish(self) -> None:
        """Close pending work at the endpoint and mark the solver finished.

        This is collective under MPI. It assembles endpoint forces and
        completes the relevant work accounts without advancing the clock or
        running another material return. Successful closure is idempotent.
        """
        self._require_usable()
        if self.finished:
            return
        if self._failure_handling == "invalidate":
            accepted = (self.time, self.step, self.previous_dt)
            self._terminal_attempt = (self.time, self.step)
            try:
                with ds.collective_phase(self.comm, "terminal finish"):
                    self._close_endpoint()
            except Exception:
                self._invalidate_terminal("finish", accepted)
                raise
            return
        with ds.collective_phase(self.comm, "atomic finish checkpoint"):
            saved = self._checkpoint()
        try:
            with ds.collective_phase(self.comm, "atomic finish"):
                self._close_endpoint()
        except Exception:
            with ds.collective_phase(self.comm, "atomic finish restore"):
                self._restore(saved)
            raise

    def _close_endpoint(self) -> None:
        evaluation = self._assemble(self.previous_dt)
        if self.cfg.distortion.corner_force:
            # The final trapezoid needs its actual geometry endpoint. Zero
            # prospective duration prevents charging an extra impulse
            # diagnostic.
            self.distortion.evaluate_corner_force(
                0.0, step=self.step, time=self.time, monitor=self.monitor
            )
        self._complete_previous_work(evaluation)
        contact_diagnostics = self.contact.complete_endpoint(
            self.previous_dt, step=self.step, time=self.time, initial_energy=self.initial_energy
        )
        if self.contact.last is not None:
            self.contact_diag = self.contact.last
            if contact_diagnostics is not None:
                self.contact_sample_time = self.time
        for channel, pending in (
            ("dc", self.distortion.dc.pending_work_cross_terms),
            ("kc", self.rigid_constraint_state.cross_term),
        ):
            if pending[0] is not None:
                self.work.complete_cross(channel)
        self.finished = True

    def observation(self) -> HistoryRow:
        """Return an accepted-state summary, reduced over physical owners.

        ``time`` is the accepted displacement time.
        ``kinetic_energy_half_step`` uses staggered velocity.
        ``strain_energy`` is the stored strain-energy diagnostic and
        ``internal_work`` is accumulated stress work. The last contact
        sample has its own ``contact_sample_time``. All ranks participate
        when the state is distributed.
        """
        self._require_usable()
        diag = self.contact_diag or {}
        return dict(
            step=self.step,
            time=self.time,
            accepted_dt=self.previous_dt,
            kinetic_energy_half_step=0.5
            * self.parallel.owned_dot(self.mass.array, self.velocity.vec.NumPy() ** 2),
            strain_energy=float(self.material.energy_total()),
            stored_contact_energy=float(diag.get("stored_contact_energy", 0.0)),
            contact_sample_time=self.contact_sample_time,
            max_penetration=diag.get("pen_max"),
            active_pair_count=diag.get("n_active"),
            min_point_volume_ratio=float(self.material.points.J_min[0]),
            min_point_stretch=float(self.material.points.sigma_min[0]),
            internal_work=float(self.work.internal_work),
            work_split_residual=float(self.work.residual()),
            **published(self.material.runtime.energy_transfers),
        )
