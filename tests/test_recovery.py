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
from gradmesh.trainer import prefix as prefixes
from gradmesh.trainer.engine import Trainer
from gradmesh.data import open_dataset

from support import DEMO, ROOT, settings, write_fixture


def stop_after_microbatch(index, rank):
    """Interrupt the coordinator once rank ``rank`` seals microbatch ``index``."""

    def hook(event):
        if (
            event.boundary == Boundary.CONTRIBUTION and event.microbatch == index
            and (event.details or {}).get("kind") == "seal" and event.rank == rank
        ):
            raise InjectedInterruption(f"after microbatch {index}")

    return hook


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

    def test_microbatch_prefix_survives_coordinator_exit_and_resumes_open_window(self):
        config = settings(workers=2)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(InjectedInterruption):
                Trainer(root, DEMO, config, hook=stop_after_microbatch(1, 1)).run(run_id="prefix")
            # The public HEAD still names the last complete window: nothing here committed.
            self.assertEqual(SnapshotStore(root).head().generation, 0)
            stored = prefixes.load(root)
            self.assertIsNotNone(stored)
            self.assertEqual(stored.completed, 1)
            self.assertEqual(stored.parent.generation, 0)
            self.assertEqual(stored.completed_samples, 2)

            report = Trainer(root, DEMO, config).resume_verified()
            self.assertTrue(report.finished)
            self.assertEqual(report.resumed_microbatches, 1)
            self.assertEqual(report.commit_generation, 8)
            self.assertIsNone(prefixes.load(root))
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
            resumed = [
                event.detail for event in EventJournal.read(root) if event.kind == "prefix_resumed"
            ]
            self.assertEqual([(item["parent"], item["completed"]) for item in resumed], [(0, 1)])
            published = [
                event.detail for event in EventJournal.read(root)
                if event.kind == "head_published" and event.detail["generation"] == 1
            ]
            self.assertEqual(published[0]["resumed_microbatches"], 1)
            self.assertEqual(published[0]["reduced_microbatches"], 1)
            # One optimizer step for the whole window, exactly once.
            self.assertEqual(SnapshotStore(root).open().state.step, 8)

    def test_microbatch_prefix_resumes_under_a_different_group_size(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(InjectedInterruption):
                Trainer(root, DEMO, settings(workers=3), hook=stop_after_microbatch(1, 2)).run()
            self.assertEqual(prefixes.load(root).completed, 1)
            report = Trainer(root, DEMO, settings(workers=2)).resume_verified()
            self.assertEqual(report.resumed_microbatches, 1)
            self.assertEqual(report.commit_generation, 8)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_prefix_from_a_committed_window_is_not_adopted(self):
        def interrupt(event):
            if event.boundary == Boundary.HEAD_PUBLISHED and event.generation == 1:
                raise InjectedInterruption("head published before the prefix was cleared")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(InjectedInterruption):
                Trainer(root, DEMO, settings(workers=2), hook=interrupt).run(run_id="stale")
            # A prefix written for the now-committed window is still on disk.
            self.assertEqual(SnapshotStore(root).head().generation, 1)
            self.assertIsNotNone(prefixes.load(root))
            report = Trainer(root, DEMO, settings(workers=2)).resume_verified()
            self.assertEqual(report.discarded_prefixes, 1)
            self.assertEqual(report.resumed_microbatches, 0)
            self.assertIsNone(prefixes.load(root))
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
            discarded = [event.detail for event in EventJournal.read(root) if event.kind == "prefix_discarded"]
            self.assertEqual(len(discarded), 1)
            self.assertIn("pending", discarded[0]["reason"])

    def test_prefix_with_a_mismatched_input_state_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(InjectedInterruption):
                Trainer(root, DEMO, settings(workers=2), hook=stop_after_microbatch(1, 1)).run(run_id="data")
            stored = prefixes.load(root)
            tampered = replace(stored, input_state="0" * 64)
            prefixes.save(root, tampered)
            report = Trainer(root, DEMO, settings(workers=2)).resume_verified()
            self.assertEqual(report.discarded_prefixes, 1)
            self.assertEqual(report.resumed_microbatches, 0)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
            discarded = [event.detail for event in EventJournal.read(root) if event.kind == "prefix_discarded"]
            self.assertIn("input state", discarded[0]["reason"])

    def test_retry_within_one_window_reduces_only_the_unfinished_microbatches(self):
        killed = []

        def hook(event):
            if (
                event.boundary == Boundary.CONTRIBUTION and event.microbatch == 1
                and (event.details or {}).get("kind") == "bucket" and not killed
            ):
                killed.append(event.rank)
                event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = Trainer(root, DEMO, settings(workers=2), hook=hook).run(run_id="retry")
            self.assertEqual(report.reformations, 1)
            # Microbatch 0 was committed to the prefix, so only microbatch 1 replays.
            self.assertEqual(report.replayed_records, 2)
            self.assertEqual(report.resumed_microbatches, 1)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))
            first = [
                event.detail for event in EventJournal.read(root)
                if event.kind == "head_published" and event.detail["generation"] == 1
            ][0]
            self.assertEqual(first["reduced_microbatches"], 1)
