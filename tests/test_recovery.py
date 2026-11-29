from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.journal import EventJournal
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.errors import Conflict, Corrupt, InjectedInterruption
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer
from gradmesh.data import open_dataset

from support import DEMO, ROOT, settings, write_fixture


class RecoveryTests(unittest.TestCase):
    def test_weighted_training_is_equivalent_on_two_and_four_processes(self):
        for kind in ("linear", "tanh-mlp"):
            for workers in (2, 4):
                with self.subTest(kind=kind, workers=workers), TemporaryDirectory() as directory:
                    root = Path(directory)
                    config = settings(workers=workers, kind=kind)
                    result = Trainer(root, DEMO, config).run(run_id="train")
                    self.assertTrue(result.finished)
                    self.assertEqual(result.commit_generation, 8)
                    self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
                    groups = [e.detail["members"] for e in EventJournal.read(root) if e.kind == "group_ready"]
                    self.assertEqual(len(groups[0]), workers)
                    self.assertEqual(len({item["pid"] for item in groups[0]}), workers)
                    self.assertGreater(result.wire["received_frames"], 0)

    def test_zero_weight_windows_advance_cursor_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            write_fixture(data, all_zero=True)
            report = Trainer(root / "work", data, settings()).run()
            self.assertEqual(report.committed_step, 0)
            self.assertEqual((report.commit_generation, report.skipped), (4, 4))
            store = SnapshotStore(root / "work")
            self.assertEqual(ReceiptReader(store).at(step=0).ref.generation, 0)
            self.assertIsNone(ReferenceRunner(open_dataset(data)).compare(store))

    def test_real_worker_recovery_rejects_old_frame_in_reformed_group(self):
        saved = []
        replayed = []

        def filter_frame(member, frame):
            if saved and member.group_epoch >= 2 and frame.kind == "bucket" and not replayed:
                replayed.append(member.group_epoch)
                return (saved[0], frame)
            return (frame,)

        killed = []

        def hook(event):
            if event.boundary == Boundary.CONTRIBUTION and event.details["kind"] == "bucket" and not killed:
                killed.append(event.rank)
                saved.append(event.details["frame"])
                event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            info = Trainer(root, DEMO, settings(), hook=hook, frame_filter=filter_frame).run()
            self.assertEqual(info.reformations, 1)
            self.assertEqual(info.final_workers, 2)
            self.assertEqual(info.replayed_records, 4)
            self.assertEqual(replayed, [2])
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
            rounds = [
                raw for event in EventJournal.read(root) if event.kind == "round_measurements"
                for raw in event.detail["rounds"]
            ]
            self.assertEqual(sum(row["stale_frames"] for row in rounds), 1)

    def test_staged_interrupt_rolls_back_and_durable_head_resumes(self):
        for boundary, generation in ((Boundary.SNAPSHOT_STAGED, 0), (Boundary.HEAD_PUBLISHED, 1)):
            def hook(event):
                if event.boundary == boundary:
                    raise InjectedInterruption(boundary)

            with self.subTest(boundary=boundary), TemporaryDirectory() as directory:
                root = Path(directory)
                config = settings()
                with self.assertRaises(InjectedInterruption):
                    Trainer(root, DEMO, config, hook=hook).run()
                store = SnapshotStore(root)
                head = store.open()
                self.assertEqual(head.ref.generation, generation)
                report = Trainer(root, DEMO, config).resume_verified(max_windows=1)
                self.assertEqual(report.commit_generation, generation + 1)
                self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store, head=head.ref))
                self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))

    def test_worker_exit_after_publication_does_not_reapply_update(self):
        lost = []

        def hook(event):
            if event.boundary == Boundary.HEAD_PUBLISHED and not lost:
                lost.append(event.generation)
                event.terminate(0)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = Trainer(root, DEMO, settings(), hook=hook).run()
            self.assertEqual(lost, [1])
            self.assertEqual(result.committed_unacknowledged, 1)
            self.assertEqual(result.replayed_records, 0)
            self.assertEqual(result.reformations, 1)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_interrupt_during_coalesced_bucket_write_replays_only_open_window(self):
        # With bucket_size=1 the worker merges every bucket frame into one
        # write window. Killing a rank while that merged write is outstanding
        # must replay only the uncommitted window; the already committed window
        # stays visible and every delivered frame still counts once.
        killed = []

        def hook(event):
            if (
                event.boundary == Boundary.CONTRIBUTION
                and event.details["kind"] == "bucket"
                and event.generation >= 1
                and not killed
            ):
                killed.append((event.generation, event.rank))
                event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = settings()
            config = replace(base, execution=replace(base.execution, bucket_size=1))
            result = Trainer(root, DEMO, config, hook=hook).run(max_windows=2)
            self.assertEqual(len(killed), 1)
            self.assertEqual(killed[0][0], 1)
            self.assertEqual(result.reformations, 1)
            self.assertEqual(result.replayed_records, 4)
            self.assertEqual(result.commit_generation, 2)
            store = SnapshotStore(root)
            self.assertEqual(store.head().generation, 2)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
            rounds = [
                raw for event in EventJournal.read(root) if event.kind == "round_measurements"
                for raw in event.detail["rounds"]
            ]
            self.assertEqual(sum(row["duplicate_frames"] for row in rounds), 0)

    def test_surviving_workers_rebind_new_group_without_reusing_old_authority(self):
        for boundary in (Boundary.CONTRIBUTION, Boundary.HEAD_PUBLISHED):
            lost = []

            def hook(event):
                if event.boundary == boundary and not lost:
                    lost.append(event.group_epoch)
                    event.terminate(0)

            with self.subTest(boundary=boundary), TemporaryDirectory() as directory:
                root = Path(directory)
                base = settings()
                config = replace(base, execution=replace(base.execution, reuse_workers=True))
                result = Trainer(root, DEMO, config, hook=hook).run()
                groups = [item.detail["members"] for item in EventJournal.read(root) if item.kind == "group_ready"]
                self.assertEqual(lost, [1])
                self.assertEqual(result.reformations, 1)
                self.assertEqual([len(group) for group in groups], [3, 2])
                previous = {item["pid"]: item["incarnation"] for item in groups[0][1:]}
                current = {item["pid"]: item["incarnation"] for item in groups[1]}
                self.assertEqual(current, previous)
                self.assertTrue(all(item["group"] == 2 for item in groups[1]))
                self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_competing_writer_and_different_plan_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, settings()).run(max_windows=1)
            with SnapshotStore(root).writer():
                with self.assertRaises(Conflict):
                    Trainer(root, DEMO).run(max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, settings(window_size=6)).run(max_windows=1)

    def test_v1_stock_reopens_and_has_historic_skipped_windows(self):
        data = open_dataset(DEMO)
        first = SnapshotStore(ROOT / "fixtures/initial")
        stock = SnapshotStore(ROOT / "fixtures/continued")
        self.assertEqual(first.open().ref.generation, 0)
        reader = ReceiptReader(stock)
        last = reader.at()
        self.assertEqual(last.ref.generation, 6)
        self.assertEqual(last.state.step, 4)
        self.assertEqual({row.receipt["workers"] for row in reader.follow()}, {2, 3})
        rows = list(reader.follow(after=2, limit=2))
        self.assertEqual([row.generation for row in rows], [3, 4])
        self.assertEqual(rows[0].receipt["kind"], "zero-weight-skip")
        self.assertIsNone(ReferenceRunner(data).compare(stock))

    def test_on_disk_tamper_is_detected_by_verified_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, settings()).run(max_windows=1)
            current = SnapshotStore(root).head()
            state = root / "snapshots" / current.digest / "state.v1.json"
            state.write_bytes(state.read_bytes() + b" ")
            with self.assertRaisesRegex(Corrupt, "digest"):
                Trainer(root, DEMO).resume_verified()
