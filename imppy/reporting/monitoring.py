"""Physical probes and accepted-state monitor output."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
import numpy.typing as npt

from imppy.config import passive_contact
from imppy.mpi import distributed as ds
from imppy.output import _report_block, collective_io
from imppy.reporting.console import Console
from imppy.reporting.diagnostics import (
    EqvPlastStrainProbe,
    PlateDispProbe,
    ProbeObservation,
    ProjectileProbe,
)
from imppy.reporting.monitor import channels_row, open_channels, open_monitor, timestep_comment
from imppy.reporting.runtime import FieldDiagnostics, SimulationDiagnostics

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.fields import NodalField
    from imppy.geometry.mesh import GmshMesh
    from imppy.reporting.diagnostics import ContactObservation, EnergyObservation
    from imppy.reporting.monitor import MonitorRow
    from imppy.reporting.runtime import ContactAreaObservation, KineticObservation, NodalObservation
    from imppy.solver import ExplicitSolver


class PlatePointProbe:
    """Evaluate the target CG1 field at the configured reference point.

    An exact nodal sample is preferred when available. Otherwise the
    reference isoparametric map is inverted once and its scalar basis is
    retained. Only the selected physical element owner contributes to
    subsequent SUM entries.
    """

    @staticmethod
    def _candidate_cells(
        coordinates: npt.NDArray[np.float64],
        cells: npt.NDArray[np.int64],
        target: npt.NDArray[np.float64],
        eligible: npt.NDArray[np.int64],
    ) -> Iterator[np.int64]:
        """Cull reference-cell boxes in chunks before exact inversion."""
        if not np.isfinite(target).all():
            raise ValueError("plate probe coordinates must be finite")
        target_scale = max(float(np.max(np.abs(target))), np.finfo(float).tiny)
        for first in range(0, len(eligible), 4096):
            indices = eligible[first : first + 4096]
            xyz = coordinates[cells[indices]]
            if not np.isfinite(xyz).all():
                raise ValueError("plate probe reference coordinates must be finite")
            scale = np.maximum(np.max(np.abs(xyz), axis=(1, 2)), target_scale)
            tolerance = 256 * np.finfo(float).eps * scale
            inside = np.all(target >= xyz.min(axis=1) - tolerance[:, None], axis=1)
            inside &= np.all(target <= xyz.max(axis=1) + tolerance[:, None], axis=1)
            yield from indices[inside]

    def __init__(
        self,
        cfg: Config,
        mesh: GmshMesh,
        displacement: NodalField,
        *,
        comm: Intracomm | None = None,
    ) -> None:
        import basix

        self.comm, self.displacement, self.owner_rank = comm, displacement, -1
        self.nodes, self.shape_values = np.empty(0, dtype=np.int64), np.empty(0)
        target = np.array([cfg.geometry.probe_x0, cfg.geometry.probe_y0, 0.0])
        names = {tag: name for name, (dim, tag) in mesh.physical_groups.items() if dim == 3}
        candidates = []

        def prepare() -> None:
            for batch in mesh.batches:
                cell = getattr(basix.CellType, batch.cell_type)
                basis = basix.create_element(
                    basix.ElementFamily.P, cell, 1, basix.LagrangeVariant.equispaced
                )
                seed = np.asarray(basix.geometry(cell)).mean(axis=0)
                plate_tags = [
                    tag
                    for tag in np.unique(batch.material_tags)
                    if cfg.body_by_material[names[int(tag)]] == 0
                ]
                eligible = np.flatnonzero(np.isin(batch.material_tags, plate_tags))
                for index in self._candidate_cells(mesh.coordinates, batch.cells, target, eligible):
                    row, number, tag = (
                        batch.cells[index],
                        batch.global_cell_ids[index],
                        batch.material_tags[index],
                    )
                    material = names[int(tag)]
                    xyz = mesh.coordinates[row]
                    scale = max(
                        float(np.max(np.abs(xyz))),
                        float(np.max(np.abs(target))),
                        np.finfo(float).tiny,
                    )
                    tolerance = 256 * np.finfo(float).eps * scale
                    exact = np.flatnonzero(np.all(xyz == target, axis=1))
                    if len(exact):
                        shape_values = np.zeros(len(row))
                        shape_values[exact[0]] = 1.0
                        candidates.append((int(number), row.copy(), shape_values, material))
                        continue
                    reference = seed.copy()
                    success = False
                    for _ in range(32):
                        table = basis.tabulate(1, reference[None, :])
                        shape_values = table[0, 0, :, 0]
                        derivative = table[1:4, 0, :, 0].T
                        jacobian = (xyz - xyz[:1]).T @ derivative
                        residual = target - (xyz[0] + shape_values @ (xyz - xyz[:1]))
                        if np.max(np.abs(residual)) <= tolerance:
                            success = True
                            break
                        correction = np.linalg.solve(jacobian, residual)
                        if not np.isfinite(correction).all():
                            break
                        reference += correction
                    if not success:
                        continue
                    reference_error = (
                        64
                        * np.finfo(float).eps
                        * (1.0 + np.linalg.norm(np.linalg.inv(jacobian), ord=np.inf) * scale)
                    )
                    inside = np.all(reference >= -reference_error) and np.all(
                        reference <= 1.0 + reference_error
                    )
                    if batch.cell_type == "tetrahedron":
                        inside = inside and reference.sum() <= 1.0 + reference_error
                    if batch.cell_type == "prism":
                        inside = inside and reference[:2].sum() <= 1.0 + reference_error
                    if inside:
                        candidates.append((int(number), row.copy(), shape_values.copy(), material))

        collective_io(mesh.comm, "plate probe reference map", prepare)
        chosen = min(candidates, key=lambda record: record[0]) if candidates else None
        rank_candidates = mesh.comm.allgather(
            None if chosen is None else (chosen[0], mesh.comm.rank, chosen[3])
        )
        candidate_owners = [candidate for candidate in rank_candidates if candidate is not None]
        if not candidate_owners:
            raise ValueError("configured u3 reference probe is not inside the target at z=0")
        number, self.owner_rank, self.material = min(candidate_owners)
        if mesh.comm.rank == self.owner_rank:
            selected = next(record for record in candidates if record[0] == number)
            self.nodes, self.shape_values = selected[1], selected[2]
        self.rank = mesh.comm.rank

    @property
    def shares_nodal_reduction(self) -> bool:
        return self.comm is not None

    def local_part(self) -> float:
        if self.rank != self.owner_rank:
            return 0.0
        return float(np.dot(self.shape_values, self.displacement.values[2, self.nodes]))

    def u3(self, observation: NodalObservation | None = None) -> float:
        if observation is not None and self.shares_nodal_reduction:
            return float(observation.plate_probe_disp_z)
        return float(ds.reduce_sum(self.comm, self.local_part()))


class EqvPlastStrainIntegral:
    """Prepared reference GP integral; activity never changes its mask."""

    def __init__(self, solver: ExplicitSolver, weights: npt.ArrayLike) -> None:
        self.solver, self.weights = solver, np.asarray(weights)
        self.scratch = (
            np.empty(solver.geometry.n_gp)
            if solver.cfg.regularization.hourglass_control == "material"
            else None
        )

    def local_sum(self) -> float:
        field = self.solver.material.history.eqp.vec.NumPy()
        if self.scratch is not None:
            self.scratch[:] = field
            hg_material = self.solver.forces.hourglass
            if hg_material is not None:
                hg_material.material_observe_eqp(self.scratch)
            field = self.scratch
        return float(np.dot(self.weights, field))


def reference_peeq_probe(cfg: Config, solver: ExplicitSolver) -> EqvPlastStrainProbe:
    """Prepare the reference-cylinder average with removed histories."""
    comm = solver.material.runtime.comm
    with ds.collective_phase(comm, "reference PEEQ preparation"):
        geometry = solver.geometry
        reference_points = geometry.reference_points
        names = {tag: name for name, (dim, tag) in solver.mesh.physical_groups.items() if dim == 3}
        material = getattr(solver.mesh, "material_tags", None)
        if material is None:  # standalone adapters may expose only cell batches
            material = np.concatenate([batch.material_tags for batch in solver.mesh.batches])
        if (
            isinstance(material, np.ndarray)
            and material.ndim == 1
            and material.dtype.kind in "iu"
            and material.dtype.itemsize <= 4
            and all(isinstance(tag, (int, np.integer)) for tag in names)
        ):
            # Physical groups already classify unique tags. Refuse the
            # first unknown tag in cell order before applying vectorized
            # membership.
            unknown = material[~np.isin(material, list(names))]
            if unknown.size:
                raise KeyError(int(unknown[0]))
            plate = np.isin(material, [tag for tag, name in names.items() if name == "plate"])
        else:
            plate = np.asarray([names[int(tag)] == "plate" for tag in material], dtype=bool)
        dx = reference_points[:, 0] - cfg.geometry.probe_x0
        dy = reference_points[:, 1] - cfg.geometry.probe_y0
        mask = (
            (dx * dx + dy * dy < cfg.geometry.probe_r**2)
            & (reference_points[:, 2] > 0.0)
            & (reference_points[:, 2] < cfg.geometry.probe_z)
            & plate[geometry.gp2el]
        )
        weights = np.where(mask, geometry.weights, 0.0)
    volume = float(ds.reduce_sum(comm, float(weights.sum())))
    return EqvPlastStrainProbe(None, None, volume, EqvPlastStrainIntegral(solver, weights), comm)


class SimulationMonitor:
    """Publish the selected monitor schema from the portable field owners.

    Only rank zero writes. The monitor, optional full-output channel and
    per-body work rows record the same observation time at their own
    printed precisions. The observation_inc column in
    plastic_work_by_body.csv carries the monitor's increment label.
    """

    @staticmethod
    def open_stream(cfg: Config, directory: Path, rank: int) -> TextIO:
        return open_monitor(
            str(directory),
            rank,
            console=Console(cfg.output.console),
            thermal=cfg.thermal.enable,
            material_hourglass=cfg.regularization.hourglass_control == "material",
            passive=passive_contact(cfg.contact),
            contact_diagnostics=cfg.output.contact_diagnostics,
            nodal=cfg.contact.kn_mode == "nodal",
        )

    def __init__(
        self,
        cfg: Config,
        solver: ExplicitSolver,
        directory: Path,
        *,
        stream: TextIO | TextIO | None = None,
    ) -> None:
        self.cfg, self.solver = cfg, solver
        mesh = solver.mesh
        comm = solver.material.runtime.comm
        self.comm, self.rank = mesh.comm, mesh.comm.rank
        self.observations = SimulationDiagnostics(
            solver.material.runtime,
            solver.mass,
            solver.velocity.vec,
            solver.mass.bullet_vertices,
            solver.geometry.n_vertices,
            solver.contact.runtime,
            solver.stability,
            solver.rigid_constraint_state,
        )
        self.projectile = ProjectileProbe.build(
            solver.mass.baseline,
            solver.mass.bullet_vertices,
            solver.geometry.n_vertices,
            solver.velocity.vec,
            solver.displacement.vec,
            owned=solver.mass.owned,
            comm=comm,
        )
        self.plate = PlateDispProbe.build(
            solver.displacement, solver.mass.bullet_vertices, solver.geometry.n_vertices, comm=comm
        )
        self.point = PlatePointProbe(cfg, mesh, solver.displacement, comm=comm)
        self.peeq = reference_peeq_probe(cfg, solver)
        self.fields = (
            FieldDiagnostics.build(
                self.observations, self.plate, self.peeq, reduction_backend="mpi4py"
            )
            if comm is not None
            else None
        )
        # Energy drift uses existing staggered monitor rows. It is separate
        # from the work residual sampled at closed levels by DeferredWork.
        self.energy_samples: dict[str, Any] = dict(
            count=0, maximum_abs=0.0, maximum_at=None, last_at=None, nonfinite=False
        )
        self.previous_energy_samples: dict[str, Any] | None = None
        self.row_spans: dict[str, tuple[int, ...]] = {}
        self.monitor = self.channels = self.plastic = None

        def open_files() -> None:
            self.monitor = self.open_stream(cfg, directory, self.rank) if stream is None else stream
            if cfg.output.console == "full":
                self.channels = open_channels(str(directory), self.rank)
            if self.rank == 0:
                self.plastic = (Path(directory) / "plastic_work_by_body.csv").open("x")
                self.plastic.write(
                    "observation_inc,time,plate_plast_work,projectile_plast_work,plast_work\n"
                )

        try:
            collective_io(mesh.comm, "monitor initialization", open_files)
        except Exception as failure:
            if stream is not None:
                self.monitor = None  # The caller retains ownership after a failed setup.
            try:
                self.close()
            except Exception as error:
                failure.add_note(str(error))
            raise

    def observe(self, *, replace_last: bool = False) -> MonitorRow:
        """Sample an accepted state, keeping each channel's time level.

        The periodic increment label refers to the completed drift's start
        index and can repeat at startup. The time coordinate is the
        accepted displacement time. Some work terms close at the next force
        evaluation.
        """
        row, energy, contact, kinetic, areas = self._sample()
        self._record_energy(energy, contact, replace_last=replace_last)
        self._publish(row, kinetic, areas, replace_last=replace_last)
        return row

    def _sample(
        self,
    ) -> tuple[
        MonitorRow,
        EnergyObservation,
        ContactObservation,
        KineticObservation,
        ContactAreaObservation,
    ]:
        """Read serial/MPI observations in the required sampling order."""
        from imppy.reporting.runtime import ContactAreaObservation, KineticObservation

        s = self.solver
        obs = self.observations
        if s.material.runtime.comm is not None:
            if self.fields is None:
                raise RuntimeError("distributed observations require field diagnostics")
            nodal = obs.nodal_sample(
                self.projectile,
                s.displacement.vec,
                probe=self.point,
                energy_channels=self.channels is not None,
            )
            kinetic = KineticObservation(
                nodal.kinetic_plate,
                nodal.kinetic_bullet,
                nodal.kinetic_orphan,
                nodal.kinetic_physical,
            )
            areas = ContactAreaObservation(*nodal.contact_areas)
            orphans = nodal.orphan_nodes
            vz, uz, vx, ux = nodal.projectile
            plate_u = self.point.u3(nodal)
            vm, eqp, maximum, peeq, thermal = self.fields.sample()
        else:
            kinetic, areas, orphans = obs.row_sums(energy_channels=self.channels is not None)
            vz, uz, vx, ux = self.projectile.sample()
            plate_u = self.point.u3()
            vm, eqp = obs.field_maxima()
            maximum = self.plate.u3_max()
            peeq = self.peeq.evaluate(integrate=None)
            thermal = obs.thermal_sample()
        energy = obs.energy(
            s.material.energy_total(),
            s.work.internal_work,
            s.work.balance,
            kinetic.plate,
            kinetic.bullet,
        )
        contact = obs.contact_observation()
        impulse = s.contact_impulse_z()
        inc = s.step if s.finished or s.step == 0 else s.step - 1
        row = obs.monitor_row(
            observation_inc=inc,
            time=s.time,
            accepted_dt=s.previous_dt if s.step else s.initial_dt,
            proposed_dt=s.current_dt,
            energy=energy,
            contact=contact,
            max_eff_von_mises_stress=vm,
            max_eqv_plast_strain=eqp,
            probes=ProbeObservation(peeq, uz, plate_u, vz, vx, ux, maximum),
            work=s.work,
            projectile_contact_impulse_z=impulse,
            contact_diag=s.contact_diag or {},
            initial=s.step == 0,
            thermal=thermal,
            orphan_nodes=orphans,
        )
        return row, energy, contact, kinetic, areas

    def _record_energy(
        self, energy: EnergyObservation, contact: ContactObservation, *, replace_last: bool
    ) -> None:
        """Update sampled drift, restoring prior samples on replacement."""
        s = self.solver
        samples = self.energy_samples
        if replace_last:
            if self.previous_energy_samples is None:
                raise ValueError("no monitor row to refresh")
            samples.clear()
            samples.update(self.previous_energy_samples)
        self.previous_energy_samples = dict(samples)
        delta = abs(
            float(energy.accounted_energy + contact.stored_contact_energy - s.initial_energy)
        )
        level = (int(s.step), float(s.time))
        samples["count"] += 1
        samples["last_at"] = level
        if not np.isfinite(delta):
            samples["nonfinite"] = True
        elif samples["maximum_at"] is None or delta > samples["maximum_abs"]:
            samples["maximum_abs"], samples["maximum_at"] = delta, level

    def _publish(
        self,
        row: MonitorRow,
        kinetic: KineticObservation,
        areas: ContactAreaObservation,
        *,
        replace_last: bool,
    ) -> None:
        """Serialize on the writer rank at the collective I/O boundary."""
        s = self.solver
        inc = row.observation_inc

        def write() -> None:
            # Prepare channel text before writing any file. Workers retain
            # observations but serialize no channel output.
            if self.monitor is None:
                raise RuntimeError("monitor stream unavailable on the writer rank")
            channel_row = None
            if self.channels is not None:
                channel_row = (
                    self.channels,
                    channels_row(
                        inc=inc,
                        time=s.time,
                        energy_transfers=s.material.runtime.energy_transfers,
                        kinetic=kinetic,
                        areas=areas,
                        erosion=s.transactions.state.erosion,
                    ),
                )
            text = row.format(mode=self.cfg.output.console)
            if s.last_selection is not None:
                if s.last_channels is None:
                    raise RuntimeError("timestep selection has no recorded channels")
                text += timestep_comment(
                    s.last_selection,
                    step=s.last_channels["step"],
                    time=s.last_channels["time"],
                    accepted_dt=s.previous_dt,
                    end_time_clipped=s.last_channels["end_time_clipped"],
                )
            self.row_spans["monitor"] = _report_block(
                self.monitor, text, self.row_spans.get("monitor") if replace_last else None
            )
            if channel_row is not None:
                stream, line = channel_row
                self.row_spans["channels"] = _report_block(
                    stream, line, self.row_spans.get("channels") if replace_last else None
                )
            if self.plastic is not None:
                energy_transfers = s.material.runtime.energy_transfers
                text = (
                    f"{inc},{s.time:.9e},{energy_transfers.plastic_plate:.9e},"
                    f"{energy_transfers.plastic_bullet:.9e},{energy_transfers.plastic:.9e}\n"
                )
                self.row_spans["plastic"] = _report_block(
                    self.plastic, text, self.row_spans.get("plastic") if replace_last else None
                )

        collective_io(self.comm, "monitor row publication", write, root_only=True)

    def close(self) -> None:
        def close() -> None:
            with ExitStack() as stack:
                for stream in (self.monitor, self.channels, self.plastic):
                    if stream is not None:
                        stack.callback(stream.close)

        collective_io(self.comm, "monitor close", close)
