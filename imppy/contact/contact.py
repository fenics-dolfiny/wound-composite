"""Serial and MPI nodal penalty contact on the physical Gmsh mesh.

Adapters connect displacement, velocity, lumped mass and surface topology
to the contact runtime. That runtime owns evaluation, history and work
accounting.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import ArrayField, ArrayVector
from imppy.fem.topology import BOUNDARY, VOLUME, TopologyView
from imppy.mpi.parallel import ParallelExecution, PhysicalVector

if TYPE_CHECKING:
    from pathlib import Path

    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.runtime import ContactRuntime
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import NodalField
    from imppy.geometry.mesh import GlobalMeshData, GmshMesh


def _visualization(cfg: Config, displacement: NodalField) -> SimpleNamespace:
    fields = SimpleNamespace(penH1=None, maskH1=None, reactH1=None)
    if cfg.output.vtk:
        mesh = displacement.mesh
        for name, components in (("penH1", 1), ("maskH1", 1), ("reactH1", 3)):
            values = np.zeros(components * len(mesh.vertex_ids))
            field = ArrayField(values, name)
            field.vec = PhysicalVector(values, mesh, components=components)
            setattr(fields, name, field)
    return fields


class _ContactAdapter:
    # Set by the SerialContact and PartitionedContact constructors.
    runtime: ContactRuntime
    startup_dt: float
    view: TopologyView | None
    last: dict[str, float | npt.NDArray[np.float64]] | None

    def visualization_fields(self) -> dict[str, npt.NDArray[np.float64]]:
        result = {}
        for name, label, components in (
            ("penH1", "penetration", 1),
            ("maskH1", "contact_active", 1),
            ("reactH1", "contact_reaction", 3),
        ):
            field = getattr(self.runtime.visualization, name)
            if field is not None:
                values = field.vec.NumPy()
                result[label] = values if components == 1 else values.reshape(3, -1).T
        return result

    def attach_reporting(self, directory: Path | None) -> Self:
        """Attach optional contact diagnostics before any evaluation."""
        if self.runtime.cfg.output.contact_diagnostics or self.runtime.cfg.output.capture:
            if directory is None:
                raise ValueError(
                    "contact witness/capture requires an output directory before startup"
                )
            from imppy.contact.record import ContactRecord

            comm = getattr(self.runtime.engine, "comm", None)
            self.runtime.record = ContactRecord(str(directory), 0 if comm is None else comm.rank)
        return self

    @property
    def force(self) -> npt.NDArray[np.float64]:
        return self.runtime.force.NumPy()

    @property
    def physical_force(self) -> PhysicalVector:
        """Return the mesh-owned force required by the explicit solver."""
        force = self.runtime.force
        if not isinstance(force, PhysicalVector):
            raise TypeError("the explicit solver requires a mesh-owned contact force")
        return force

    def evaluate(
        self,
        dt: float,
        *,
        step: int,
        time: float,
        do_viz: bool = False,
        removal_event: bool = False,
    ) -> dict[str, float | npt.NDArray[np.float64]]:
        self.runtime.prepare_step(step)
        self.last = self.runtime.evaluate(
            dt, do_viz=do_viz, step=step, time=time, removal_event=removal_event
        )
        self.runtime.publish_step(self.last)
        return self.last

    def book(self, dt: float, *, step: int, time: float, initial_energy: float) -> None:
        r = self.runtime
        if self.last is None:
            raise RuntimeError("contact step accounting requires an evaluation")
        r.book_step(
            dt,
            step=step,
            time=time,
            initial_energy=initial_energy,
            n_deleted=int(np.count_nonzero(r.cells.array == 0.0)),
            diag=self.last,
        )
        r.accept_step()

    def complete_endpoint(
        self, dt: float, *, step: int, time: float, initial_energy: float
    ) -> dict[str, float] | None:
        diag = self.runtime.complete_endpoint(
            dt, step=step, time=time, initial_energy=initial_energy
        )
        if diag is not None:
            self.last = diag
        return diag

    def snapshot(
        self,
        *,
        transaction: dict[
            str, dict[str, float] | tuple[float | npt.NDArray[np.float64], ...] | None
        ]
        | None = None,
    ) -> dict[str, Any]:
        """Retain one contact image when the transaction already has it.

        Both images belong to the same accepted endpoint. The transaction
        owns the state, accounting, topology and distributed engine image;
        the adapter adds its evaluation and failure lifecycle. Direct users
        still receive a complete independent image without a transaction.
        """
        r = self.runtime
        shared = transaction
        return dict(
            state=copy.deepcopy(r.state) if shared is None else shared["cstate"],
            accounting=copy.deepcopy(r.accounting)
            if shared is None
            else shared["contact_accounting"],
            last=copy.deepcopy(self.last),
            topology=(r.topo if r.engine is not None else copy.deepcopy(r.topo))
            if shared is None
            else shared["ctopo"],
            endpoint=r.topology_snapshot() if shared is None else shared["contact_topology_motion"],
            transitions=copy.deepcopy(r.transitions),
            engine=(None if r.engine is None else r.engine.transaction_snapshot())
            if shared is None
            else shared["distributed_contact"],
            deletion_note=r.deletion_note,
            last_evaluated_step=r.last_evaluated_step,
            failure=copy.deepcopy(r.failure),
        )

    def restore(self, snapshot: dict[str, Any]) -> None:
        from imppy.contact.state import restore_contact_state

        r = self.runtime
        restore_contact_state(r.state, snapshot["state"])
        r.accounting, self.last, r.topo = (
            snapshot["accounting"],
            snapshot["last"],
            snapshot["topology"],
        )
        if r.engine is not None:
            r.engine.restore(snapshot["engine"])
        r.restore_topology_snapshot(snapshot["endpoint"])
        for name in snapshot["transitions"].__dataclass_fields__:
            setattr(r.transitions, name, getattr(snapshot["transitions"], name))
        r.deletion_note, r.last_evaluated_step = (
            snapshot["deletion_note"],
            snapshot["last_evaluated_step"],
        )
        r.failure = snapshot["failure"]


class SerialContact(_ContactAdapter):
    def __init__(
        self,
        cfg: Config,
        reference: GlobalMeshData,
        displacement: NodalField,
        velocity: NodalField,
        cells: CellActivity,
        mass: npt.NDArray[np.float64],
        energy_transfers: EnergyTransfers,
        *,
        kernels: ContactKernels | None = None,
    ) -> None:
        from imppy.contact.accounting import ContactAccounting
        from imppy.contact.kernels import select_contact_kernels
        from imppy.contact.runtime import ContactRuntime
        from imppy.contact.setup import build_contact_setup, build_contact_topology
        from imppy.contact.state import ContactState
        from imppy.regncontrol.stability import StepTransitions

        view = TopologyView(reference, cfg.body_by_material)
        bullet = view.body_vertices(1, cfg.body_by_material)
        if not len(bullet) or not len(view.body_vertices(0, cfg.body_by_material)):
            raise ValueError("impact contact needs disjoint target and projectile volumes")
        setup = build_contact_setup(
            cfg, view, BOUNDARY, view.h_min, reference=reference.coordinates, volume_region=VOLUME
        )
        topology = build_contact_topology(
            cfg, view, BOUNDARY, VOLUME, reference.coordinates, bullet, setup=setup
        )
        mesh = getattr(displacement, "mesh", None)
        force = (
            PhysicalVector(np.zeros(3 * view.nv), mesh)
            if mesh is not None
            else ArrayVector(np.zeros(3 * view.nv))
        )
        kernels = select_contact_kernels(cfg, comm=None) if kernels is None else kernels
        startup = setup.startup_bound(cfg, topology, mass)
        self.runtime = ContactRuntime(
            cfg=cfg,
            setup=setup,
            topo=topology,
            state=ContactState(kin_planes=[None]),
            cells=cells,
            kernels=kernels,
            displacement=displacement,
            velocity=velocity,
            vel_half=velocity.vec,
            force=force,
            history_force=force.CreateVector(),
            mass=mass,
            visualization=_visualization(cfg, displacement),
            accounting=ContactAccounting(),
            energy_transfers=energy_transfers,
            transitions=StepTransitions(),
        )
        self.view, self.startup_dt, self.last = view, startup, None


class PartitionedContact(_ContactAdapter):
    def __init__(
        self,
        cfg: Config,
        mesh: GmshMesh,
        displacement: NodalField,
        velocity: NodalField,
        cells: CellActivity,
        mass: npt.NDArray[np.float64],
        energy_transfers: EnergyTransfers,
        *,
        parallel: ParallelExecution | None = None,
        kernels: ContactKernels | None = None,
    ) -> None:
        from imppy.contact.accounting import ContactAccounting
        from imppy.contact.kernels import select_contact_kernels
        from imppy.contact.runtime import ContactRuntime
        from imppy.contact.setup import ContactInitialization, compact_topology
        from imppy.contact.state import ContactState
        from imppy.regncontrol.stability import StepTransitions

        parallel = ParallelExecution(mesh) if parallel is None else parallel
        if parallel.contact_payload is None:
            parallel.prepare_partitions(cfg, contact=True, colour_elements=cfg.distortion.dc_cell)
        part = parallel.contact_payload
        if part is None:
            raise ValueError("partitioned contact needs a distributed physical mesh")
        initialization = ContactInitialization(part.setup, part)
        topology = compact_topology(
            part.mesh.vertex_ids,
            part.faces,
            part.slave_areas,
            part.setup.role,
            slave_entries=part.slave_entries,
        )
        digest = part.topology_sha256
        state = ContactState(kin_planes=[None])
        kernels = select_contact_kernels(cfg, comm=mesh.comm) if kernels is None else kernels
        engine = ContactRuntime.build_engine(cfg, mesh.comm, part, kernels, state)
        master = part.bullet_nodes if part.setup.reverse_pass else part.plate_nodes
        startup = part.setup.startup_bound(
            cfg,
            topology,
            mass,
            comm=mesh.comm,
            nodal_startup=part.nodal_startup,
            master_nodes=master,
        )
        force = parallel.vector()
        self.runtime = ContactRuntime(
            cfg=cfg,
            setup=part.setup,
            topo=topology,
            state=state,
            cells=cells,
            kernels=kernels,
            displacement=displacement,
            velocity=velocity,
            vel_half=velocity.vec,
            force=force,
            history_force=force.CreateVector(),
            mass=mass,
            visualization=_visualization(cfg, displacement),
            accounting=ContactAccounting(),
            energy_transfers=energy_transfers,
            transitions=StepTransitions(),
            engine=engine,
            distributed_counts=initialization.counters(cfg, digest, mesh.comm),
        )
        self.view, self.parallel = None, parallel
        self.startup_dt, self.last = startup, None


def build_contact(
    cfg: Config,
    mesh: GmshMesh,
    displacement: NodalField,
    velocity: NodalField,
    cells: CellActivity,
    mass: npt.NDArray[np.float64],
    energy_transfers: EnergyTransfers,
    *,
    parallel: ParallelExecution | None = None,
    kernels: ContactKernels | None = None,
    output_directory: Path | None = None,
) -> PartitionedContact | SerialContact:
    """Select the existing law owner without changing authored settings."""
    if mesh.comm.size > 1:
        result = PartitionedContact(
            cfg,
            mesh,
            displacement,
            velocity,
            cells,
            mass,
            energy_transfers,
            parallel=parallel,
            kernels=kernels,
        )
        return result.attach_reporting(output_directory)
    if mesh.reference is None:
        raise ValueError("serial contact requires the global reference mesh")
    blocks, offset = [], 0
    for batch in mesh.batches:
        blocks.append(
            replace(
                batch,
                cells=mesh.vertex_ids[batch.cells],
                global_cell_ids=np.arange(offset, offset + len(batch.cells)),
            )
        )
        offset += len(batch.cells)
    reference = replace(mesh.reference, cell_blocks=tuple(blocks))
    serial = SerialContact(
        cfg, reference, displacement, velocity, cells, mass, energy_transfers, kernels=kernels
    )
    return serial.attach_reporting(output_directory)


def build_inactive_contact(
    cfg: Config,
    mesh: GmshMesh,
    displacement: NodalField,
    velocity: NodalField,
    cells: CellActivity,
    mass: npt.NDArray[np.float64],
    energy_transfers: EnergyTransfers,
) -> _ContactAdapter:
    """Build a zero contact operator for explicitly contact-free cases."""
    import basix
    from mpi4py import MPI

    from imppy.contact.accounting import ContactAccounting
    from imppy.contact.runtime import ContactRuntime, InactiveSetup, InactiveTopology
    from imppy.contact.state import ContactState
    from imppy.regncontrol.stability import StepTransitions

    h_min = np.inf
    for batch in mesh.batches:
        for edge in basix.topology(getattr(basix.CellType, batch.cell_type))[1]:
            vectors = (
                mesh.coordinates[batch.cells[:, edge[0]]]
                - mesh.coordinates[batch.cells[:, edge[1]]]
            )
            h_min = min(h_min, float(np.min(np.linalg.norm(vectors, axis=1), initial=np.inf)))
    h_min = mesh.comm.allreduce(h_min, op=MPI.MIN)
    zero = np.zeros(len(mesh.vertex_ids))
    zero.flags.writeable = False

    class InactiveRuntime(ContactRuntime):
        def exterior_faces(self) -> None:
            # No contact surface is built on this path. Its area channels
            # are unavailable, rather than an invented measurement of zero.
            return None

        def prepare_step(self, step: int) -> None:
            pass

        def evaluate(
            self, dt: float, *, do_viz: bool, step: int, time: float, removal_event: bool = False
        ) -> dict[str, float | npt.NDArray[np.float64]]:
            return dict(
                stored_contact_energy=0.0,
                n_active=0,
                pen_max=0.0,
                dt_pair_min=1e9,
                knode_acc=zero,
                cnode_acc=zero,
                fric_dD_sum=0.0,
                fric_power=0.0,
                damp_work=0.0,
            )

        def publish_step(self, diag: dict[str, float | npt.NDArray[np.float64]]) -> None:
            self.accounting.last_diag.update(diag)

        def publish(self, diag: dict[str, Any]) -> None:
            self.accounting.last_diag.update(diag)

        def book_step(
            self,
            dt: float,
            *,
            step: int,
            time: float,
            initial_energy: float,
            n_deleted: int,
            diag: dict[str, float | npt.NDArray[np.float64]],
        ) -> None:
            self.initial_energy = initial_energy

        def complete_endpoint(
            self, dt_prev: float, *, step: int, time: float, initial_energy: float
        ) -> None:
            return None

        def prepass(self, **kwargs: object) -> None:
            return None

        def refresh_surface(
            self, *, step: int, report: Callable[..., Any] | None, time: float = 0.0
        ) -> bool:
            return False

        def supports_topology_split(self) -> bool:
            return False

        def supports_retiming(self) -> bool:
            return True

        def retime_evaluation(
            self, diag: dict[str, Any], *, old_dt: float, new_dt: float, step: int
        ) -> None:
            return None

    result = _ContactAdapter()
    force = PhysicalVector(np.zeros(3 * len(mesh.vertex_ids)), mesh)
    result.runtime = InactiveRuntime(
        cfg=cfg,
        setup=InactiveSetup(
            h_contact=h_min,
            h_min=h_min,
            d_kin=h_min,
            n_verts=len(mesh.vertex_ids),
            ref_coords=mesh.coordinates,
        ),
        topo=InactiveTopology(),
        state=ContactState(kin_planes=[None]),
        cells=cells,
        kernels=None,
        displacement=displacement,
        velocity=velocity,
        vel_half=velocity.vec,
        force=force,
        history_force=force.CreateVector(),
        mass=mass,
        visualization=SimpleNamespace(penH1=None, maskH1=None, reactH1=None),
        accounting=ContactAccounting(),
        energy_transfers=energy_transfers,
        transitions=StepTransitions(),
    )
    result.startup_dt, result.last, result.view = 1e9, None, None
    return result
