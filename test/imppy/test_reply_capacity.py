"""Reply-team CPU budgets, independent of MPI and native dependencies."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imppy.mpi import execution


class ReplyCapacityTests(unittest.TestCase):
    def test_reply_teams_follow_available_cpu_capacity(self) -> None:
        for team in (2, 16, 32, 64):
            with self.subTest(team=team):
                records = [(tuple(range(2 * team)), "", 1, team, (), None)] * 2
                self.assertEqual(execution.reply_pool_error(records, team), "")
                records = [(tuple(range(2 * team - 1)), "", 1, team, (), None)] * 2
                self.assertIn("oversubscription", execution.reply_pool_error(records, team))

    def test_explicit_reply_pool_checks_are_preserved(self) -> None:
        pool = tuple(range(30))
        records = [(tuple(range(32)), "", 1, 16, pool, None)] * 2
        self.assertEqual(execution.reply_pool_error(records, 16), "")
        self.assertIn("needs 32", execution.reply_pool_error(records, 17))
        self.assertIn("no own CPU", execution.reply_pool_error([(pool, "", 1, 2, pool, None)], 2))
        self.assertIn(
            "does not contain", execution.reply_pool_error([((31,), "", 1, 2, pool, None)], 2)
        )
        records[1] = (tuple(range(32)), "", 1, 16, (), None)
        self.assertIn("different contact reply pools", execution.reply_pool_error(records, 16))

    def test_lending_requires_distinct_rank_cpus(self) -> None:
        admit = execution.lend_admission_error
        records = [((i,), "", 1, 2, (), None) for i in range(256)]
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(admit(records, 2), "")
            self.assertIn("256", admit(records + records[:1], 2))
            self.assertIn("oversubscription", admit(records[:1] * 2, 2))
            self.assertIn("reply_threads", admit(records, 1))
            self.assertIn("logical CPU", admit([((0, 1), "", 1, 2, (), None)], 2))
            self.assertIn("idle-core pool", admit([((0,), "", 1, 2, (1,), None)], 2))
        with patch.object(sys, "platform", "darwin"):
            self.assertIn("Linux", admit(records, 2))

    def test_conflicting_rank_masks_still_fail(self) -> None:
        # A sufficient union does not make an undersized pinned subset
        # usable.
        records = [
            ((0, 1), "", 1, 2, (), None),
            ((0, 1), "", 1, 2, (), None),
            ((2, 3, 4, 5), "", 1, 2, (), None),
        ]
        self.assertIn("oversubscription", execution.reply_pool_error(records, 2))

    def test_nonpositive_team_sizes_are_rejected(self) -> None:
        records = [((0, 1), "", 1, 1, (), None)]
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                self.assertIn("positive integer", execution.reply_pool_error(records, value))
