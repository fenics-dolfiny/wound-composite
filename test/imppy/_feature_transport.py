"""Distributed field reductions, sparse requests and force assembly."""

import unittest
from collections.abc import Callable
from contextlib import closing

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import COMM, mesh_fixture

from imppy.contact.distributed.solver import DistributedContactStats
from imppy.contact.distributed.transport import (
    OwnerExchange,
    PeerSearchExchange,
    TopologyQueryPackets,
)
from imppy.fem.fields import ArrayVector, NodalField, PhysicalExchange
from imppy.mpi.distributed import (
    collective_phase,
    first_found,
    inner_products,
    owned_rows_mean,
    reduce_vec,
)
from imppy.mpi.parallel import PhysicalVector
from imppy.output import collective_io

_Query = tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, np.ndarray]]


@unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
class TransportFeatureTests(FeatureCase):
    def _reject(self, expected: str, action: Callable[[], object]) -> None:
        message = ""
        try:
            action()
        except RuntimeError as err:
            message = str(err)
        self._check(expected in message, message or f"expected {expected}")

    def test_pair_work_follows_physical_owner(self) -> None:
        from fractions import Fraction

        from _mesh_fixture import configuration

        from imppy.contact.topology import pair_joint_work, pair_quadrature_gross

        with mesh_fixture() as mesh:
            runtime = self._solver(configuration(), mesh, contact=True).contact.runtime
            engine = self._required(runtime.engine, "distributed contact")
            part = engine.part.mesh
            owned = part.vertex_ids[part.owned_vertices]
            nodes = COMM.allgather(int(owned[0]) if owned.size else None)
            source = self._required(nodes[1], "first worker vertex")
            old = (source, 1, Fraction(1))
            new = (source, 1, Fraction(1, 2**55))
            before = (old,) if COMM.rank == 2 else ()
            after = (new,) if COMM.rank == 1 else ()
            self._reject("duplicate", lambda: pair_joint_work(runtime, (old,), ()))
            wrong = ((source, 2, Fraction(1)),) if COMM.rank == 1 else ()
            self._reject("non-owner", lambda: pair_joint_work(runtime, (), wrong))

            # Signed work rounds to nearest, gross work rounds outward.
            joint = pair_joint_work(runtime, before, after)
            gross = pair_quadrature_gross(runtime, before, after)
            want = (1.0, np.nextafter(1.0, 2.0)) if COMM.rank == 1 else (0.0, 0.0)
            self._check(joint == want and gross == want[0], "owner work or rounding differs")

    def test_colour_increments_and_deferred_rejection(self) -> None:
        """Two tetrahedra share an edge owned by the first worker."""
        from imppy.fem.colour_transport import ColourSweep, ColourTransport, build_colour_routes

        rank = COMM.rank
        cells: list[tuple[int, ...]] = [(0, 1, 2, 3), (2, 3, 4, 5)]
        maps = [np.empty(0, np.int64), np.arange(4), np.arange(2, 6)]
        routes = build_colour_routes(cells, [0, 1], [1, 2], maps)
        nodes = maps[rank]
        with closing(PhysicalExchange(COMM, nodes, np.where(nodes < 4, 1, 2))) as exchange:
            local = np.arange(len(nodes)).reshape(-1, 4)
            plan = ColourTransport(
                exchange, routes[rank], local, np.array([rank - 1] if rank else [], dtype=np.int64)
            )
            baseline = np.tile(nodes, 3).astype(float)
            increment = np.array([1.0, -2.0, 4.0])[:, None]
            for deferred in (False, True):
                sweep = ColourSweep(plan, (0, 1), deferred=deferred)
                # Inject after packing to exercise the receiver. Deferred
                # refusal must surface before the next halo starts.
                v = baseline.copy()
                sweep.prepare(0, v, baseline)
                if rank == 1:
                    sends, _, _, _ = plan.plans[0]
                    for _, buffer in sends:
                        buffer.fill(np.nan)

                def complete() -> None:
                    sweep.finish(0, v, baseline)
                    if deferred:
                        with collective_phase(COMM, "next colour"):
                            sweep.prepare(1, v, baseline)

                self._reject("nonfinite direct-colour received", complete)
                self._close(v, baseline)
                self._check(sweep.pending is None, "stale deferred refusal")

                # Retry in both directions. The second update travels
                # from a cell owner to the physical owner of the edge.
                for colour in (0, 1):
                    before = v.copy()
                    if rank == colour + 1:
                        v.reshape(3, -1)[:] += (colour + 1) * increment
                    sweep.prepare(colour, v, before)
                    sweep.finish(colour, v, before)
                factor = (nodes < 4).astype(float) + 2.0 * (nodes >= 2)
                self._close(v, baseline + (increment * factor).ravel(), rtol=0.0, atol=0.0)

    def test_physical_exchange_retries(self) -> None:
        """All ranks reject bad metadata and fields before publication."""
        rank = COMM.rank
        ids = np.arange(3)
        for owner, reason in ((COMM.size, "node owners"), (2, "absent or unowned")):
            owners = ids.copy()
            if rank == 1:
                owners[0] = owner
            with self.assertRaisesRegex(ValueError, reason):
                PhysicalExchange(COMM, ids, owners)
        with closing(PhysicalExchange(COMM, ids, ids)) as exchange:
            with self.assertRaisesRegex(ValueError, "counts differ"):
                exchange.forward(np.ones(3 * (rank + 1)), components=rank + 1)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                exchange.forward(np.ones(3), components=int(rank != 1))
            for bad, reason in (
                (np.full(3, np.inf), "nonfinite authoritative"),
                (np.ones(2), "storage"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    exchange.forward(bad if rank == 2 else np.ones(3), components=1)
            for invalid, reason in (
                ("alias", "independent storage"),
                ("value", "nonfinite"),
                ("shape", "paired storage"),
            ):
                first = np.where(ids == rank, rank + 1.0, -1.0)
                second = first * 2
                if rank == 2:
                    if invalid == "alias":
                        second = first
                    elif invalid == "value":
                        second[rank] = np.inf
                    else:
                        second = second[:-1]
                before = first.copy(), second.copy()
                with self.assertRaisesRegex(ValueError, reason):
                    exchange.forward_pair(first, second, components=1)
                self._close(first, before[0])
                self._close(second, before[1])

            first = np.where(ids == rank, rank + 1.0, np.nan)
            second = -first
            exchange.forward_pair(first, second, components=1)
            self._close(first, [1.0, 2.0, 3.0])
            self._close(second, [-1.0, -2.0, -3.0])

            partials = np.full(3, np.finfo(float).max)
            self._reject("nonfinite assembled", lambda: exchange.sum(partials, components=1))
            self._close(partials, np.finfo(float).max)
            partials.fill(rank + 1.0)
            exchange.sum(partials, components=1, forward=True)
            self._close(partials, 6.0)
        with self.assertRaisesRegex(ValueError, "closed"):
            exchange.forward_pair(first, second, components=1)
        with self.assertRaisesRegex(ValueError, "closed"):
            exchange.forward(first, components=1)

    def test_owner_fetch_and_contact_return(self) -> None:
        """Two requesters share nodes. Only their owners receive force."""
        rank = COMM.rank
        stats = DistributedContactStats()
        # Different local numbering, one unused node and poisoned ghosts.
        local = np.roll([40, 31, 12, 21, 54], rank) if rank else np.empty(0, dtype=np.int64)
        owned = local % 2 + 1 == rank
        fields = np.column_stack((local, -local)).astype(float)
        fields[~owned] = np.nan

        def exchange() -> OwnerExchange:
            return OwnerExchange(COMM, {int(n): i for i, n in enumerate(local)}, owned)

        first, second, forces = exchange(), exchange(), exchange()
        nodes = np.array([12, 21, 31, 40] if rank else [], dtype=np.int64)
        hosts = nodes % 2 + 1
        # The two inventories interleave in the combined return order.
        left, right = nodes[::2], nodes[1::2]
        owners = hosts[::2]
        staged = first.rebuild_fetch(left, owners, fields, stats=stats)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            staged.consume()
        staged.transfer(stats)
        got = collective_io(COMM, "read staged fields", staged.consume)
        self._close(got, np.column_stack((left, -left)))
        peak = np.array([float(rank)])
        for factor in (1, 2):
            peak[0] = factor * rank
            got = second.fetch_requested(
                None,
                None,
                factor * fields[:, :1],
                fields[:, 1:],
                stats=stats,
                prepare=lambda: (right, hosts[1::2]),
                max_values=peak,
            )
            self._close(got, np.column_stack((factor * right, -right)))
            self._close(peak, [factor * 2])

        second_route = self._required(second.route, "second fetch route")

        def contributions() -> np.ndarray:
            forces.compose_routes(nodes, hosts, (staged.route, second_route), stats)
            return rank * np.column_stack((nodes, -nodes)).astype(float)

        compact = forces.assemble_compact(None, stats, prepare=contributions)
        rows = np.flatnonzero(owned & (local != 54))
        self._close(compact.rows, rows)
        self._close(compact.values, 3 * fields[rows])
        values = collective_io(COMM, "compose", contributions)
        dense = forces.fork().assemble_values(values, stats)
        expected = np.zeros_like(fields)
        expected[rows] = 3 * fields[rows]
        self._close(dense, expected)
        self._close(compact.values, expected[rows])

        self._reject(
            "either values", lambda: forces.assemble_compact(values, stats, prepare=contributions)
        )
        self._reject(
            "one row", lambda: forces.assemble_values(values[:1] if rank == 2 else values, stats)
        )
        self._close(forces.assemble_values(values, stats), expected)
        with self.assertRaisesRegex(ValueError, "requires established"):
            forces.compose_routes(nodes, hosts, (), stats)
        if rank:
            with self.assertRaisesRegex(ValueError, "nodes differ"):
                forces.compose_routes(nodes[::-1], hosts, (staged.route, second_route), stats)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                forces.compose_routes(nodes, hosts, (staged.route, staged.route), stats)

        # One bad host must leave the established route usable everywhere.
        wrong = owners.copy()
        if rank == 1:
            wrong[0] = 2
        self._reject("non-owner", lambda: first.fetch_requested(left, wrong, fields, stats=stats))
        self._check(first.route is staged.route, "failed route replaced the live one")
        wrong[0:1] = COMM.size
        self._reject(
            "one valid physical owner",
            lambda: first.fetch_requested(left, wrong, fields, stats=stats, rebuild=True),
        )
        self._check(first.route is staged.route, "rejected host changed route")
        retry = first.fetch_requested(left, owners, fields, stats=stats, rebuild=False)
        self._close(retry, np.column_stack((left, -left)))

        # A forced rebuild publishes the global maximum of the refreshed
        # fields, and invalidates outstanding transfers on the old route.
        def refresh() -> None:
            peak[0] = rank + 1

        got = first.fetch_requested(
            left, owners, fields, stats=stats, rebuild=True, prepare=refresh, max_values=peak
        )
        self._close(peak, [3])
        self._close(got, np.column_stack((left, -left)))
        with self.assertRaisesRegex(ValueError, "replaced"):
            staged.consume()

    def test_native_search_packets_and_history(self) -> None:
        """A remote owner returns current fields with reusable topology."""
        from importlib import import_module

        query, owner = COMM.rank == 1, COMM.rank == 2
        a, b = 2**53 + 1, 2**53 + 2
        neighbors: list[int] = []
        left = (a, [0, 1, 2], [0, 1, 2, 3], neighbors, 2, 0.5, [[0, 1, 4]], (7, *range(1, 9)))
        right = (b, [5, 6, 7], [5, 6, 7, 8], neighbors, 1, 1.0)
        metadata = {i: (2, [i, -i, 0]) for i in range(9)}
        native = import_module("imppy.contact.cpp._contact_cpp")
        self._reject(
            "invalid contact face record width",
            lambda: native.NativeContactSearch(COMM.py2f(), 2, [left[:5]] if owner else [], {}),
        )
        search = native.NativeContactSearch(
            COMM.py2f(), 2, [left, right] if owner else [], metadata if owner else {}
        )
        # Two z-normal prisms cover x in [-2, 2] and [1, 5]. Split
        # the two hits on the left face across separate batches.
        fields = np.zeros((2, 73))
        fields[:, :8] = [[x, 0, 0, 0, 0, 1, 1, 0] for x in (0, 3)]
        fields[0, 8:] = np.arange(1, 66)
        geometry = fields if owner else fields[:0]
        nodes = np.array([a + 2, a + 3, a + 4] if query else [], np.int64)
        points = np.array([[x, 0, 10] for x in (0, 6, 1.5)])[: len(nodes)]
        box = [0, 0, 10, 6, 0, 10]
        empty = nodes[:0]

        def unaligned(x: np.ndarray) -> np.ndarray:
            return np.frombuffer(b"\0" + x.tobytes(), x.dtype, offset=1).reshape(x.shape)

        for bad, reason in (
            (np.array([2**63], np.uint64), "exceeds signed int64"),
            (nodes.astype(float), "integer arrays"),
            (nodes[:1], "field shape mismatch"),
        ):
            ids = bad if query else nodes
            self._reject(
                reason, lambda: search.evaluate(geometry, ids, points, empty, empty, box, 1)
            )
        result = search.evaluate(
            unaligned(geometry), unaligned(nodes), points, empty, empty, box, 1, batch=2
        )

        def compare() -> None:
            pools = {n: values.tolist() for n, values in result["candidates"].items()}
            self.assertEqual(pools, {a + 2: [a], a + 3: [], a + 4: [a, b]} if query else {})
            self.assertEqual(result["faces"], [right, left] if query else [])
            self.assertEqual(result["metadata"], metadata if query else {})
            expected = {a: fields[0].tolist(), b: fields[1, :8].tolist()}
            self.assertEqual(result["geometry"], expected if query else {})

        collective_io(COMM, "native search replies", compare)
        # The retained topology survives a bad lookup. Moving the face
        # still changes the reply, even without a new generation.
        fields[0, 0] = -20
        required = np.array([a] if query else [], np.uint64)
        expected = {
            "faces": [left] if query else [],
            "metadata": {i: metadata[i] for i in range(5)} if query else {},
            "geometry": {a: fields[0, :8].tolist()} if query else {},
            "candidates": {},
        }

        def history(ids: np.ndarray, generation: int) -> object:
            return search.evaluate(
                geometry[:, :8], empty, points[:0], ids, ids, box, generation, history_only=True
            )

        self._reject("history face has no owner", lambda: history(nodes[:1], 1))
        sizes = []
        for generation in (1, 2):
            before = search.counters["search_bytes_received"]
            reply = history(required, generation)
            sizes.append(search.counters["search_bytes_received"] - before)
            collective_io(COMM, "native history", lambda: self.assertEqual(reply, expected))
        self._check(not query or 0 < sizes[0] < sizes[1], "expected topology only on refresh")

    def test_peer_query_recovery(self) -> None:
        """Agree a one-rank failure, then repeat in cyclic peer order."""
        rank = COMM.rank
        exchange = PeerSearchExchange(COMM, 2, DistributedContactStats())
        # Exercise identities for which a float64 round trip loses bits.
        base = 2**53 + 1
        seen: list[int] = []
        fault = ""

        def fail(stage: str) -> None:
            if rank == 1 and stage == fault:
                raise ValueError(f"injected {stage} failure")

        def request(peer: int) -> _Query:
            fail("request")
            return (
                np.array([base + rank]),
                np.array([[rank, peer, 0.25]]),
                np.array([base]),
                (rank, np.array([base + peer])),
            )

        def reply(query: _Query) -> tuple[int]:
            fail("reply")
            ids, coords, history, (source, known) = query
            self.assertEqual(list(ids), [base + source])
            self.assertEqual(list(history), [base])
            self.assertEqual(list(known), [base + rank])
            np.testing.assert_array_equal(coords, [[source, rank, 0.25]])
            return (rank,)

        def consume(value: tuple[int]) -> None:
            fail("consume")
            seen.append(value[0])

        def finish() -> list[int]:
            fail("finalize")
            return seen

        def run() -> list[int] | None:
            seen.clear()
            return exchange.roundtrip(
                request,
                reply,
                consume,
                label="contact query",
                request_codec=TopologyQueryPackets,
                finalize=finish,
            )

        for fault in ("request", "reply", "consume", "finalize"):
            self._reject(f"injected {fault} failure", run)
        fault = ""
        exchange = exchange.fork(DistributedContactStats())
        self._check(run() == [rank, (rank + 1) % 3, (rank + 2) % 3], "wrong reply order")


class ReductionFeatureTests(FeatureCase):
    def test_submesh_partials(self) -> None:
        """One unit contribution per incident cell on the mixed mesh."""
        with mesh_fixture(mixed=True) as mesh:
            field = NodalField(mesh, components=2)
            unit = np.array([[1.0], [-3.0]])
            tables = {
                kind: np.repeat(unit, len(piece.dof_to_physical), axis=1)
                for kind, piece in mesh.submeshes.items()
            }
            # Node tags in the independent HEX8, wedge and tetrahedron
            # input. The first two interface nodes belong to all three.
            counts = {11: 1, 23: 3, 37: 3, 41: 1, 53: 1, 67: 2, 79: 2, 83: 1, 97: 2, 101: 1, 113: 1}
            expected = unit * np.array([counts[tag] for tag in mesh.node_tags])
            field.values.fill(17.0)
            for missing in (True, False):
                bad = tables.copy()
                if COMM.rank == COMM.size - 1:
                    name = next(iter(bad))
                    if missing:
                        del bad[name]
                    else:
                        bad[name] = bad[name][:1]
                reason = "one partial table" if missing else "invalid submesh partial"
                with self.assertRaisesRegex(ValueError, reason):
                    field.from_submesh_partials(bad)
                self._close(field.values, 17.0)
            field.from_submesh_partials(tables)
            self._close(field.values, expected * mesh.owned_mask)
            field.from_submesh_partials(tables, forward=True)
            self._close(field.values, expected)

    def test_distributed_observations(self) -> None:
        """Ignore empty owners but propagate every failed observation."""
        rank, size = COMM.rank, COMM.size
        last = rank == size - 1
        sample = 4.5 if last else np.nan
        self._close(first_found(COMM, last, sample, "sample"), 4.5)
        with self.assertRaisesRegex(RuntimeError, "not evaluable|no rank"):
            first_found(COMM, False, np.nan, "sample")
        with self.assertRaisesRegex(RuntimeError, "invalid field"):
            first_found(COMM, True, 1.0, "sample", error="invalid field" if last else "")
        error = ValueError if size == 1 else RuntimeError
        with self.assertRaisesRegex(error, "must be finite"):
            first_found(COMM, True, np.inf if last else 1.0, "sample")
        with self.assertRaisesRegex(error, "must be finite"):
            with collective_phase(COMM, "peak", max_count=1) as peak:
                peak[0] = np.nan if last else 0

        # A failed observation must leave the next reductions usable.
        pair = np.array([[rank, size - rank]], dtype=float)
        for op, expected in (
            ("min", [0, 1]),
            ("max", [size - 1, size]),
            ("sum", [size * (size - 1) // 2, size * (size + 1) // 2]),
        ):
            result = reduce_vec(COMM, pair, op)
            self._close(result, expected)
            self._check(not np.shares_memory(result, pair), "reduction aliased its input")

    def test_physical_vector_layout_and_private_scratch(self) -> None:
        from imppy.mpi.parallel import ParallelExecution

        with mesh_fixture(mixed=True) as mesh:
            execution = ParallelExecution(mesh)
            vector = execution.vector()
            scalar = execution.vector(components=1)
            with self.assertRaisesRegex(ValueError, "positive"):
                execution.vector(components=0)
            with self.assertRaisesRegex(ValueError, "storage"):
                execution.vector(np.zeros(vector.size + 1))
            with self.assertRaisesRegex(ValueError, "parallel status"):
                vector.SetParallelStatus("other")
            if COMM.size > 1:
                with self.assertRaisesRegex(ValueError, "ownership"):
                    vector.SetParallelStatus("NOT_PARALLEL")
            with self.assertRaisesRegex(ValueError, "matching completed"):
                vector._imppy_inner_product(scalar)
            with self.assertRaisesRegex(ValueError, "same physical"):
                vector._imppy_owner_publication(vector, scalar)
            a, b = vector.NumPy(), vector.NumPy().copy()
            with self.assertRaisesRegex(ValueError, "positive integer"):
                execution.prepare_pair_publication(a, b, components=0)
            owned = np.tile(mesh.owned_mask, 3)
            with self.assertRaisesRegex(ValueError, "prepared mesh"):
                execution.mechanics(vector, owned)
            # Even ranks without cells must traverse every active colour.
            colours = mesh.element_ids % 2
            plan = execution.mechanics(vector, owned, colours)
            trial = plan.fork()
            trial.scratch.NumPy().fill(42.0)
            self._check(not plan.scratch.NumPy().any(), "shared trial scratch")
            groups = trial.groups(np.arange(len(colours)))
            self._check(len(groups) == 2, "missing colour")
            for c, group in enumerate(groups):
                self._close(group, np.flatnonzero(colours == c))
            local = np.array([len(colours)], float)
            total, largest = trial.mixed(local, local)
            local.fill(-1)
            self._close(total, [mesh.global_cell_count])
            self._close(largest, [max(COMM.allgather(len(colours)))])
        with self.assertRaisesRegex(ValueError, "closed"):
            execution.prepare_pair_publication(a, b)

    def test_owned_work_and_means(self) -> None:
        """Count work once per node and ignore poisoned ghost rows."""
        with mesh_fixture(mixed=True) as mesh:
            rank, size = COMM.rank, COMM.size
            vector = PhysicalVector(np.ones(len(mesh.owned_mask)), mesh, components=1)
            force = ArrayVector(-vector.NumPy())
            error = ValueError if size == 1 else RuntimeError
            with self.assertRaisesRegex(error, "wrong shape"):
                inner_products(
                    COMM, [], sums=(0.0,), prepare_sums=lambda: () if rank == 0 else (1,)
                )
            with self.assertRaisesRegex(error, "mixes physical"):
                inner_products(COMM, [(vector, vector), (force, vector)])
            if size > 1:
                with self.assertRaisesRegex(RuntimeError, "require physical"):
                    inner_products(COMM, [(force, vector)])
            else:
                with self.assertRaisesRegex(ValueError, "missing force"):
                    inner_products(COMM, [(None, vector)])
                self._close(inner_products(COMM, [(force, vector)]), [-mesh.global_vertices])
            sums = (float(np.count_nonzero(mesh.owned_mask)),)
            self._close(inner_products(COMM, [], sums=sums), [mesh.global_vertices])
            work = inner_products(COMM, [(vector, vector)], sums=sums)
            self._close(work, [mesh.global_vertices] * 2)
            rows = np.tile([1.0, -2.0, 3.0], (len(mesh.owned_mask), 1))
            rows[~mesh.owned_mask] = np.nan
            self._close(
                owned_rows_mean(COMM, rows, mesh.owned_mask, mesh.global_vertices), [1, -2, 3]
            )
