from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.coverage import CoverageAudit
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.checkpoint.transfer import check_export, export_checkpoint, import_checkpoint
from gradmesh.config import Config
from gradmesh.data import Cursor, OrderSchedule, open_dataset
from gradmesh.data.order import (
    APPEARANCE_RULE, LEGACY_RULE, EpochOrder, OrderPlan, appearance_order, legacy_order, migrate_order,
    propose_order_migration, read_order_plan, register_order_migration, write_order_plan,
)
from gradmesh.errors import Conflict, Corrupt, Invalid
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer

from support import DEMO, ROOT, settings


class OrderMigrationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = open_dataset(DEMO)
        self.config = Config.load(ROOT / "configs/demo.toml")

    def _schedule(self, workspace, run_id):
        plan = read_order_plan(workspace)
        return OrderSchedule(self.dataset, seed=self.config.seed, plan=plan, run_id=run_id)

    def test_legacy_workspace_has_no_plan_and_verifies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="legacy")
            self.assertIsNone(read_order_plan(root))
            self.assertFalse((root / "order.v1.json").exists())
            self.assertIsNone(ReferenceRunner(self.dataset).compare(SnapshotStore(root)))

    def test_migration_freezes_in_progress_epoch_and_rules_later_epochs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # Consume one window inside epoch 0, leaving it unfinished.
            report = Trainer(root, DEMO, self.config).run(run_id="migrate", max_windows=1)
            self.assertEqual((report.cursor_epoch, report.cursor_ordinal), (0, 6))

            proposal = migrate_order(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE)
            self.assertEqual(proposal.frozen_epoch, 0)
            plan = read_order_plan(root)
            self.assertEqual(plan.first_epoch, 1)
            # The unfinished epoch keeps its exact legacy order.
            self.assertEqual(plan.ids(0, self.dataset), legacy_order(self.dataset, self.config.seed, 0))
            # Later epochs use the appearance rule.
            self.assertEqual(plan.ids(1, self.dataset), appearance_order(self.dataset))

    def test_consumed_positions_and_receipts_are_not_rewritten(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="keep", max_windows=2)
            store = SnapshotStore(root)
            before = [row.to_json() for row in ReceiptReader(store).follow()]
            head_before = store.head()
            migrate_order(store, self.dataset, rule=APPEARANCE_RULE)
            # Migration never publishes a snapshot.
            self.assertEqual(store.head(), head_before)
            after = [row.to_json() for row in ReceiptReader(store).follow()]
            self.assertEqual(before, after)

    def test_repeated_migration_is_idempotent_and_consumes_no_tickets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="idem", max_windows=1)
            store = SnapshotStore(root)
            head = store.head()
            migrate_order(store, self.dataset, rule=APPEARANCE_RULE)
            plan = read_order_plan(root)
            second = migrate_order(store, self.dataset, rule=APPEARANCE_RULE)
            self.assertTrue(second.already_registered)
            self.assertIsNone(second.frozen_epoch)
            self.assertEqual(read_order_plan(root), plan)
            self.assertEqual(store.head(), head)
            # Migration only accepts concrete non-legacy rules; legacy is simply
            # the absence of a plan and cannot be forced over an existing one.
            with self.assertRaises(Invalid):
                migrate_order(store, self.dataset, rule=LEGACY_RULE)

    def test_plan_generated_then_exit_before_registration_resumes_old_positions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="gap", max_windows=1)
            store = SnapshotStore(root)
            head = store.head()
            # Generation only; the process "exits" before registering.
            proposal = propose_order_migration(store, self.dataset, rule=APPEARANCE_RULE)
            self.assertFalse((root / "order.v1.json").exists())
            # Restart resumes along the authoritative old positions, unchanged.
            report = Trainer(root, DEMO, self.config).run(max_windows=1)
            self.assertEqual(report.commit_generation, head.generation + 1)
            # The stale proposal can no longer be registered because HEAD moved.
            with self.assertRaises(Conflict):
                register_order_migration(store, proposal)
            # Registering a fresh proposal pins the still-unfinished epoch.
            frozen = register_order_migration(store, propose_order_migration(store, self.dataset, rule=APPEARANCE_RULE))
            self.assertEqual(read_order_plan(root), frozen)

    def test_migration_mid_second_epoch_freezes_only_that_epoch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # Complete epoch 0 and part of epoch 1.
            Trainer(root, DEMO, self.config).run(run_id="mid", max_windows=4)
            state = SnapshotStore(root).open().state
            self.assertEqual(state.cursor.epoch, 1)
            self.assertGreater(state.cursor.ordinal, 0)
            proposal = propose_order_migration(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE)
            self.assertEqual(proposal.frozen_epoch, 1)
            plan = proposal.plan
            self.assertEqual(plan.ids(0, self.dataset), legacy_order(self.dataset, self.config.seed, 0))
            self.assertEqual(plan.ids(1, self.dataset), legacy_order(self.dataset, self.config.seed, 1))
            register_order_migration(SnapshotStore(root), proposal)
            Trainer(root, DEMO, self.config).resume_verified()
            schedule = self._schedule(root, "mid")
            self.assertIsNone(ReferenceRunner(self.dataset, schedule=schedule).compare(SnapshotStore(root)))

    def test_worker_and_reference_agree_after_resume_with_new_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="agree", max_windows=1)
            migrate_order(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE)
            report = Trainer(root, DEMO, self.config).resume_verified()
            self.assertTrue(report.finished)
            store = SnapshotStore(root)
            # Workers, the reference, and the coverage audit all resolve the
            # same durable plan and agree with the committed trajectory.
            self.assertIsNone(ReferenceRunner(self.dataset).compare(store))
            schedule = self._schedule(root, "agree")
            self.assertIsNone(ReferenceRunner(self.dataset, schedule=schedule).compare(store))
            self.assertTrue(CoverageAudit(self.dataset, store).check()["verified"])
            # The new rule genuinely differs from the legacy one it replaced.
            plan = read_order_plan(root)
            self.assertNotEqual(
                plan.ids(1, self.dataset), legacy_order(self.dataset, self.config.seed, 1),
            )

    def test_fault_inside_reordered_epoch_replays_consistently(self):
        config = replace(self.config, execution=replace(self.config.execution, reuse_workers=True))
        killed = []

        def hook(event):
            if event.boundary == Boundary.CONTRIBUTION and event.details["kind"] == "bucket" and not killed:
                if SnapshotStore(root).open().state.cursor.epoch >= 1:
                    killed.append(event.rank)
                    event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, config).run(run_id="fault", max_windows=1)
            migrate_order(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE)
            report = Trainer(root, DEMO, config, hook=hook).run()
            self.assertTrue(report.finished)
            self.assertTrue(killed)
            self.assertEqual(report.reformations, 1)
            schedule = self._schedule(root, "fault")
            self.assertIsNone(ReferenceRunner(self.dataset, schedule=schedule).compare(SnapshotStore(root)))

    def test_fresh_appearance_run_is_ordered_by_records_file(self):
        config = replace(self.config, order_rule=APPEARANCE_RULE)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = Trainer(root, DEMO, config).run(run_id="fresh")
            self.assertTrue(report.finished)
            plan = read_order_plan(root)
            self.assertIsNotNone(plan)
            for epoch in range(config.epochs):
                self.assertEqual(plan.ids(epoch, self.dataset), appearance_order(self.dataset))
            schedule = OrderSchedule(self.dataset, seed=config.seed, plan=plan, run_id="fresh")
            self.assertIsNone(ReferenceRunner(self.dataset, schedule=schedule).compare(SnapshotStore(root)))
            self.assertTrue(CoverageAudit(self.dataset, SnapshotStore(root)).check()["verified"])
            # A workspace pinned to appearance rejects a legacy request.
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, replace(config, order_rule=LEGACY_RULE)).run()

    def test_appearance_order_is_topology_independent(self):
        from gradmesh.audit.comparison import TrajectoryComparison

        config = replace(self.config, order_rule=APPEARANCE_RULE)
        narrow = replace(config, execution=replace(config.execution, workers=2, bucket_size=4))
        with TemporaryDirectory() as directory:
            left, right = Path(directory) / "left", Path(directory) / "right"
            Trainer(left, DEMO, config).run(run_id="topology")
            Trainer(right, DEMO, narrow).run(run_id="topology")
            comparison = TrajectoryComparison().compare(SnapshotStore(left), SnapshotStore(right))
            self.assertTrue(comparison.equivalent, comparison.difference)
            self.assertEqual(comparison.left_sizes, {3})
            self.assertEqual(comparison.right_sizes, {2})

    def test_plan_binding_rejects_foreign_run_or_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="bound", max_windows=1)
            migrate_order(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE)
            plan = read_order_plan(root)
            with self.assertRaises(Corrupt):
                OrderSchedule(self.dataset, seed=self.config.seed, plan=plan, run_id="other")
            with self.assertRaises(Corrupt):
                OrderSchedule(self.dataset, seed=self.config.seed + 1, plan=plan, run_id="bound")

    def test_orphan_plan_from_failed_fresh_start_is_cleared_on_legacy_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            # Simulate an aborted fresh appearance start: a plan exists but no HEAD.
            plan = OrderPlan(
                "aborted", self.dataset.identity.fingerprint, self.config.seed,
                APPEARANCE_RULE, 0,
                {0: EpochOrder(0, APPEARANCE_RULE, appearance_order(self.dataset))},
            )
            root.mkdir(parents=True)
            write_order_plan(root, plan)
            self.assertIsNone(SnapshotStore(root).head())
            report = Trainer(root, DEMO, self.config).run(run_id="retry")
            self.assertTrue(report.finished)
            # A legacy retry must not inherit the abandoned appearance plan.
            self.assertIsNone(read_order_plan(root))
            self.assertIsNone(ReferenceRunner(self.dataset).compare(SnapshotStore(root)))

    def test_plan_roundtrips_through_v1(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self.config).run(run_id="rt", max_windows=1)
            plan = propose_order_migration(SnapshotStore(root), self.dataset, rule=APPEARANCE_RULE).plan
            self.assertEqual(OrderPlan.from_v1(plan.to_v1()), plan)
            # A stored order always wins over the plan rule at resolution time.
            frozen = OrderSchedule(self.dataset, seed=self.config.seed, plan=plan, run_id="rt")
            self.assertEqual(frozen.ids(0), legacy_order(self.dataset, self.config.seed, 0))

    def test_portable_checkpoint_carries_the_order_plan(self):
        config = replace(self.config, order_rule=APPEARANCE_RULE)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            Trainer(work, DEMO, config).run(run_id="port", max_windows=2)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive, generation=1)
            self.assertIsNotNone(index.order)
            self.assertIsNotNone(check_export(archive).order)
            restored = SnapshotStore(root / "restored")
            import_checkpoint(archive, restored, required_dataset=self.dataset.identity.fingerprint)
            self.assertEqual(read_order_plan(restored.root), read_order_plan(work))
            report = Trainer(restored.root, DEMO, config).resume_verified(max_windows=1)
            self.assertEqual(report.commit_generation, 2)
            schedule = OrderSchedule(
                self.dataset, seed=config.seed, plan=read_order_plan(restored.root), run_id="port",
            )
            self.assertIsNone(ReferenceRunner(self.dataset, schedule=schedule).compare(restored))


class ScheduleWindowPlannerTests(unittest.TestCase):
    def test_window_planner_uses_schedule_override(self):
        from gradmesh.data import WindowPlanner

        dataset = open_dataset(DEMO)
        plan = settings().plan(dataset)
        schedule = OrderSchedule(dataset, seed=plan.seed)
        # Without an explicit plan the schedule matches the legacy planner.
        legacy = WindowPlanner(dataset, seed=plan.seed, epochs=plan.epochs, window=4, microbatch=2)
        scheduled = WindowPlanner(
            dataset, seed=plan.seed, epochs=plan.epochs, window=4, microbatch=2, schedule=schedule,
        )
        cursor = Cursor()
        while (left := legacy.plan(cursor)) is not None:
            right = scheduled.plan(cursor)
            self.assertEqual(left, right)
            cursor = left.end
