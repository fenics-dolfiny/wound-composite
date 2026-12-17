"""Contact history transfer between workers with a coordinator."""

import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture
from mpi4py.MPI import Intracomm

from imppy.contact.distributed import migration, volume
from imppy.contact.distributed.solver import DistributedContact, DistributedContactStats
from imppy.contact.distributed.surface import ContactFace
from imppy.contact.state import ContactState
from imppy.output import collective_io


@dataclass(frozen=True)
class Episode:
    face: int
    vertices: tuple[int, ...]
    weights: tuple[float, ...]
    stiffness: float
    energy: float
    slip: tuple[float, ...]


_Tasks = dict[int, tuple[int, float, Episode | None]]


def _tasks(
    state: ContactState,
    nodes: npt.NDArray[np.int64],
    faces: tuple[ContactFace, ...],
    homes: dict[int, int],
    areas: dict[int, float],
) -> _Tasks:
    """Compare by global identity even when a packet renumbers a face."""
    data: _Tasks = {node: (homes[node], area, None) for node, area in areas.items()}
    active = state.engage
    for i, face in active["face"].items():
        node = int(nodes[i])
        episode = Episode(
            faces[face].number,
            tuple(int(nodes[v]) for v in active["verts"][i]),
            tuple(active["w"][i]),
            active["Kn"][i],
            active["E"][i],
            tuple(state.slip_history[i, face]),
        )
        data[node] = homes[node], areas[node], episode
    return data


def live_tasks(engine: DistributedContact) -> _Tasks:
    return _tasks(
        engine.state,
        engine.nodes,
        engine.faces,
        engine.task_homes,
        engine.part.assigned_slave_areas,
    )


class MigrationFeatureTests(FeatureCase):
    def _check_empty_entry_transfer(self) -> None:
        from imppy.contact.distributed.entries import EntryFace, SlaveEntries

        face = EntryFace((4, 5, 6), (1, 1, 2), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        normal = (0.0, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "invalid contact"):
            replace(face, vertices=(4, 4, 6))
        with self.assertRaisesRegex(ValueError, "rows and faces"):
            SlaveEntries({4: []}, {4: [face]})
        with self.assertRaisesRegex(ValueError, "oriented"):
            SlaveEntries({4: [(1.0, normal)]})
        with self.assertRaisesRegex(ValueError, "keys"):
            SlaveEntries({}, {4: []})
        with self.assertRaisesRegex(ValueError, "ownership"):
            SlaveEntries({4: [(1.0, normal)] * 2}, {4: [face, replace(face, hosts=(2, 1, 2))]})

        # An empty entry list still belongs to exactly one worker.
        plan = {4: 2} if COMM.rank == 1 else {}
        table = SlaveEntries({4: []})
        with self.assertRaisesRegex(RuntimeError, "no entry list"):
            migration.route_slave_entries(COMM, SlaveEntries(), plan)
        with self.assertRaisesRegex(RuntimeError, "duplicate custody"):
            migration.route_slave_entries(COMM, table if COMM.rank else None, plan)
        moved = migration.route_slave_entries(COMM, table if COMM.rank == 1 else None, plan)
        self._check(moved == (None, {}, table)[COMM.rank], "empty entry lost or duplicated")
        self.assertEqual(table, {4: []})

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_history_migration_rejection_and_retry(self) -> None:
        self._check_empty_entry_transfer()
        cfg = configuration(scenario=dict(mu_fric=0.25))
        with mesh_fixture(cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh, contact=True, dt=2e-9)
            for _ in range(9):
                solver.advance(2e-8)
            engine = self._required(solver.contact.runtime.engine, "contact engine")
            self._check(engine.kernels.distributed_contact is not None, "native migration required")
            before = COMM.allgather(collective_io(COMM, "read tasks", lambda: live_tasks(engine)))
            self.assertFalse(before[0])
            self.assertTrue(before[1].keys().isdisjoint(before[2]))
            active = [
                (rank, node)
                for rank in (1, 2)
                for node, (_, _, episode) in before[rank].items()
                if episode is not None and episode.stiffness > 0 and episode.energy > 0
            ]
            self.assertTrue(active, "expected a loaded pair")
            owner, node = min(active)
            dest = 3 - owner
            plan = {node: dest} if COMM.rank == owner else {}
            after = [worker.copy() for worker in before]
            after[dest][node] = after[owner].pop(node)
            initial_overrides = dict(engine.home_overrides)

            def check_live(moved: bool) -> None:
                def check() -> None:
                    expected = after if moved else before
                    self.assertEqual(live_tasks(engine), expected[COMM.rank])
                    overrides = initial_overrides.copy()
                    if moved and COMM.rank == owner:
                        overrides[node] = dest
                    self.assertEqual(engine.home_overrides, overrides)

                collective_io(COMM, "check history custody", check)

            # Stage with the Python reference before native routing.
            outgoing = collective_io(
                COMM,
                "pack history",
                lambda: migration.pack_history(engine, [node]) if COMM.rank == owner else None,
            )
            packet = COMM.bcast(outgoing, root=owner)

            collective_io(
                COMM,
                "stage reference transfer",
                lambda: self._stage(engine, plan, packet, dest, after[COMM.rank]),
            )
            check_live(False)

            # Run the same transfer through the reference packet exchange
            # before testing native rejection, rollback and retry.
            snapshot = solver._checkpoint()
            with patch.object(engine, "kernels", replace(engine.kernels, distributed_contact=None)):
                self._check(not engine.migrate_slaves({}), "empty transfer changed custody")
                self._check(engine.migrate_slaves(plan), "reference transfer did not run")
                check_live(True)
            solver._restore(snapshot)
            check_live(False)

            snapshot = solver._checkpoint()
            self._reject_missing_support(engine, plan, node, dest)
            check_live(False)
            self._check(engine.migrate_slaves(plan), "migration did not run")
            check_live(True)
            solver._restore(snapshot)
            check_live(False)
            self._check(engine.migrate_slaves(plan), "retry did not run")
            check_live(True)
            solver.advance(2e-8)
            solver.finish()
            self._check(solver.time == 2e-8, "retry did not reach the endpoint")

    def _stage(
        self,
        engine: DistributedContact,
        plan: dict[int, int],
        packet: migration.HistoryTransfer,
        dest: int,
        expected: _Tasks,
    ) -> None:
        if COMM.rank == 0:
            return
        if COMM.rank == dest:
            with self.assertRaisesRegex(ValueError, "endpoint boundary"):
                migration.merge_histories(engine, plan, [replace(packet, step=packet.step + 1)])
            with self.assertRaisesRegex(ValueError, "duplicate contact history"):
                migration.merge_histories(engine, plan, [packet, packet])
            with self.assertRaisesRegex(ValueError, "volume support"):
                migration.merge_histories(engine, plan, [replace(packet, volume=None)])
            # A late rejection has already remapped the received state.
            # Give each attempt its own copy, like a fresh MPI receive.
            for areas, reason in (
                (packet.areas, "entry tables"),
                ({}, "volume support and slave measures"),
            ):
                staged = replace(
                    packet, areas=areas, entries=None, state=migration.staging_state(packet.state)
                )
                with self.assertRaisesRegex(ValueError, reason):
                    migration.merge_histories(engine, plan, [staged])
            with self.assertRaisesRegex(ValueError, "migrated task custody"):
                migration.merge_histories(
                    engine, plan, [replace(packet, volume=volume.VolumeTable())]
                )
            incomplete = migration.staging_state(packet.state)
            del incomplete.engage["Kn"]
            with self.assertRaisesRegex(ValueError, "history schema"):
                migration.merge_histories(engine, plan, [replace(packet, state=incomplete)])
            face = packet.faces[0]
            changed = replace(face, order=face.order + 1)
            with self.assertRaisesRegex(ValueError, "face topology"):
                migration.merge_histories(
                    engine, plan, [replace(packet, faces=(*packet.faces, changed))]
                )
            node, (owner, coords) = next(iter(engine.metadata.items()))
            conflict = packet.metadata | {node: (owner, np.asarray(coords) + 1)}
            with self.assertRaisesRegex(ValueError, "vertex ownership"):
                migration.merge_histories(engine, plan, [replace(packet, metadata=conflict)])
        incoming = [packet] if COMM.rank == dest else []
        view, state = migration.merge_histories(engine, plan, iter(incoming))
        self.assertEqual(
            _tasks(
                state,
                view["nodes"],
                view["faces"],
                view["task_homes"],
                view["part"].assigned_slave_areas,
            ),
            expected,
        )

    def _reject_missing_support(
        self,
        engine: DistributedContact,
        plan: dict[int, int],
        node: int,
        dest: int,
    ) -> None:
        # Drop support only after all ranks complete the real exchange.
        route = volume.route_slave_volume

        dropped = False

        def drop_support(
            comm: Intracomm,
            table: volume.VolumeTable | None,
            destinations: dict[int, int],
            stats: DistributedContactStats | None = None,
        ) -> volume.VolumeTable | None:
            nonlocal dropped
            result = route(comm, table, destinations, stats)
            if comm.rank == dest and result is not None:
                dropped = node in result
                return result.select(set(result) - {node})
            return result

        rejection = ""
        with patch.object(volume, "route_slave_volume", drop_support):
            try:
                engine.migrate_slaves(plan)
            except RuntimeError as error:
                rejection = str(error)
        self._check(dropped == (COMM.rank == dest), "expected exactly one missing record")
        self._check("volume support and slave measures disagree" in rejection, rejection)
