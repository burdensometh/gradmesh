from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from gradmesh.audit.attempts import AttemptLedger
from gradmesh.audit.comparison import TrajectoryComparison
from gradmesh.audit.coverage import CoverageAudit
from gradmesh.audit.explain import GradientExplainer
from gradmesh.audit.precision import PrecisionReference
from gradmesh.audit.profile import TrainingProfile
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.checkpoint.inventory import take_inventory
from gradmesh.checkpoint.transfer import check_export, export_checkpoint, import_checkpoint
from gradmesh.collective.inbox import FrameInbox
from gradmesh.collective.wire import Frame, WireStats
from gradmesh.data import Cursor, open_dataset
from gradmesh.data.preview import PlanPreview
from gradmesh.errors import Conflict, Corrupt, InjectedInterruption
from gradmesh.group.control import ManualClock, StartupPause
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer

from support import DEMO, ROOT, settings


class ObservationTests(unittest.TestCase):
    def test_decimal_coverage_inventory_and_gradient_explainer_on_real_stock(self):
        data = open_dataset(DEMO)
        store = SnapshotStore(ROOT / "fixtures/continued")
        self.assertIsNone(PrecisionReference(data, precision=64).compare(store))
        result = CoverageAudit(data, store).check()
        self.assertTrue(result["verified"])
        self.assertEqual([epoch["tickets"] for epoch in result["epochs"]], [13, 13])
        self.assertEqual([epoch["skipped"] for epoch in result["epochs"]], [1, 1])
        inv = take_inventory(store)
        self.assertTrue(inv.consistent)
        self.assertEqual((inv.visible, inv.object_count, inv.unreachable), (7, 7, 0))
        report = GradientExplainer(data, store).explain(
            generation=2, tensor="hidden.weight", address=(1, 2), precision=54,
        ).to_json(limit=2)
        self.assertEqual(report["sample_count"], 6)
        self.assertTrue(report["terms_truncated"])
        self.assertEqual(len(report["terms"]), 2)
        self.assertIsNotNone(report["decimal_numerator"])
        self.assertAlmostEqual(report["reference_gradient"], report["committed_gradient"], places=11)

    def test_compare_reports_short_history_and_can_compare_a_prefix(self):
        with TemporaryDirectory() as d:
            left, right = Path(d) / "left", Path(d) / "right"
            Trainer(left, DEMO, settings(workers=2)).run(max_windows=2)
            Trainer(right, DEMO, settings(workers=3)).run(max_windows=1)
            comparison = TrajectoryComparison()
            ls, rs = SnapshotStore(left), SnapshotStore(right)
            self.assertTrue(comparison.compare(ls, rs, through=1).equivalent)
            result = comparison.compare(ls, rs)
            self.assertEqual(result.difference.field, "history_length")
            self.assertEqual(result.left_sizes, {2})
            self.assertEqual(result.right_sizes, {3})
    def test_transfer_prefix_preserves_identity_and_group_epoch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            destination = SnapshotStore(root / "restored")
            cfg = settings()
            Trainer(work, DEMO, cfg).run(run_id="portable", max_windows=1)
            Trainer(work, DEMO, cfg).run(max_windows=1)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive, generation=1)
            self.assertEqual(index.group_floor, 2)
            self.assertEqual(check_export(archive), index)
            with self.assertRaises(Conflict):
                import_checkpoint(archive, destination, required_dataset="0" * 64)
            import_checkpoint(archive, destination, required_dataset=open_dataset(DEMO).identity.fingerprint)
            import_checkpoint(archive, destination)
            self.assertEqual(destination.head(), index.head)
            result = Trainer(destination.root, DEMO, cfg).resume_verified(max_windows=1)
            self.assertEqual(result.commit_generation, 2)
            self.assertEqual(destination.open().receipt.group_epoch, 3)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(destination))

    def test_corrupt_transfer_never_installs_head(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            Trainer(work, DEMO, settings()).run(max_windows=1)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive)
            target = SnapshotStore(root / "restore")
            wrong = archive / "snapshots" / index.head.digest / "state.v1.json"
            wrong.write_bytes(wrong.read_bytes()[:-3])
            with self.assertRaises(Corrupt):
                import_checkpoint(archive, target)
            self.assertIsNone(target.head())

    def test_missing_journal_publication_resolves_from_authority(self):
        def fault(event):
            if event.boundary == Boundary.HEAD_PUBLISHED:
                raise InjectedInterruption("after head")

        with TemporaryDirectory() as directory:
            work = Path(directory)
            with self.assertRaises(InjectedInterruption):
                Trainer(work, DEMO, settings(), hook=fault).run()
            summary = AttemptLedger(SnapshotStore(work)).scan().summary()
            self.assertEqual(summary["outcomes"], {"committed": 1})
            self.assertTrue(summary["attempts"][0]["missing_publication_event"])
            self.assertEqual(TrainingProfile(work).summary()["missing_or_partial_window_measurements"], 1)

    def test_plan_preview_same_window_for_different_rank_counts(self):
        dataset = open_dataset(DEMO)
        planner = PlanPreview(dataset, settings().plan(dataset))
        preview = list(planner.inspect(Cursor(), windows=2, worker_counts=(2, 4)))
        self.assertEqual(len(preview), 2)
        for view in preview:
            self.assertEqual([plan.rank_count for plan in view.layouts], [2, 4])
            for plan in view.layouts:
                self.assertAlmostEqual(sum(rank.effective_weight for step in plan.shards for rank in step), view.weight)
                self.assertEqual(sum(rank.count for step in plan.shards for rank in step), view.window.sample_count)
            self.assertGreater(preview[0].layouts[1].empty_ranks, preview[0].layouts[0].empty_ranks)

    def test_worker_install_gate_prevents_dispatch_after_restart(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            cfg = settings()
            Trainer(workspace, DEMO, cfg).run(max_windows=1)
            hold = StartupPause.create(group_epoch=2, rank=1)
            dispatch = Event()

            def hook(event):
                if event.boundary == Boundary.SHARDS_SENT:
                    dispatch.set()

            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(
                    Trainer(workspace, DEMO, cfg, hook=hook, startup_pause=hold).resume_verified,
                    max_windows=1,
                )
                try:
                    self.assertTrue(hold.observed())
                    self.assertFalse(dispatch.wait(0.05))
                    self.assertEqual(SnapshotStore(workspace).head().generation, 1)
                finally:
                    hold.unblock()
                self.assertEqual(result.result(timeout=8).commit_generation, 2)
                self.assertTrue(dispatch.is_set())

    def test_replayed_window_after_controlled_logical_timeout(self):
        clock = ManualClock()
        faulted = []

        def hook(event):
            if event.boundary == Boundary.SHARDS_SENT and not faulted:
                clock.advance(6)
                faulted.append(event.group_epoch)

        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            result = Trainer(workspace, DEMO, settings(), hook=hook, clock=clock).run(max_windows=1)
            self.assertEqual(faulted, [1])
            self.assertEqual(result.reformations, 1)
            self.assertEqual(result.replayed_records, 4)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(workspace)))

    def test_fragmented_frame_is_not_exposed_early_and_tracks_bytes(self):
        stats = WireStats()
        inbox = FrameInbox(stats)
        first = Frame("seal", {"example": 4})
        second = Frame("bucket", {"example": [2, 3]})
        raw = first.encode() + second.encode()
        inbox.feed(raw[:2])
        self.assertTrue(inbox.unfinished)
        self.assertFalse(inbox.pending)
        inbox.feed(raw[2:-1])
        self.assertEqual(inbox.pop(), first)
        self.assertTrue(inbox.unfinished)
        inbox.feed(raw[-1:])
        self.assertEqual(inbox.pop(), second)
        self.assertFalse(inbox.unfinished)
        self.assertEqual(stats.received_frames, 2)
        self.assertEqual(stats.received_bytes, len(raw))
