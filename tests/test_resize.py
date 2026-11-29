"""Dynamic worker-count resize requests applied at committed window boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event as ThreadEvent
import unittest

from gradmesh.audit.journal import EventJournal
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.data import open_dataset
from gradmesh.errors import Conflict, Invalid
from gradmesh.group.faults import Boundary
from gradmesh.group.resize import ResizeControl
from gradmesh.trainer.engine import Trainer

from support import DEMO, settings


def journal_events(root):
    return list(EventJournal.read(root))


def resize_events(root):
    return [event for event in journal_events(root) if event.kind == "resize_applied"]


def group_ready_events(root):
    return [event for event in journal_events(root) if event.kind == "group_ready"]


class ResizeControlTests(unittest.TestCase):
    def test_identical_retry_is_idempotent_and_conflicting_retry_rejected(self):
        control = ResizeControl()
        first = control.submit("req-1", 4)
        duplicate = control.submit("req-1", 4)
        self.assertTrue(first.applied)
        self.assertFalse(duplicate.applied)
        self.assertTrue(duplicate.duplicated)
        self.assertEqual((first.request_id, first.workers), (duplicate.request_id, duplicate.workers))
        self.assertEqual(len(control), 1)
        with self.assertRaisesRegex(Conflict, "req-1"):
            control.submit("req-1", 5)
        # The conflicting submission must not have replaced the registered target.
        drained = control.drain()
        self.assertEqual([(item.request_id, item.workers) for item in drained], [("req-1", 4)])

    def test_drain_clears_all_pending_and_orders_by_submission(self):
        control = ResizeControl()
        control.submit("a", 2)
        control.submit("b", 5)
        self.assertTrue(control.pending())
        drained = control.drain()
        self.assertEqual([item.request_id for item in drained], ["a", "b"])
        self.assertEqual(control.drain(), ())
        self.assertFalse(control.pending())
        self.assertEqual(len(control), 0)

    def test_worker_count_is_bounded(self):
        control = ResizeControl()
        with self.assertRaises(Invalid):
            control.submit("too-small", 1)
        with self.assertRaises(Invalid):
            control.submit("too-large", 65)
        with self.assertRaises(Invalid):
            control.submit("bad identity", 3)

    def test_multiple_pending_requests_apply_last_target(self):
        control = ResizeControl()
        control.submit("grow", 5)
        control.submit("shrink", 2)
        self.assertEqual(control.drain()[-1].workers, 2)


class ResizeTrainingTests(unittest.TestCase):
    def _trainer(self, root, *, workers=3, hook=None):
        kwargs = {} if hook is None else {"hook": hook}
        return Trainer(root, DEMO, settings(workers=workers), **kwargs)

    def test_resize_takes_effect_only_at_next_window_and_preserves_trajectory(self):
        fired = ThreadEvent()

        def hook(event):
            # The first window's collective is already dispatched when shards are sent.
            if event.boundary == Boundary.SHARDS_SENT and not fired.is_set():
                fired.set()
                trainer.request_resize("grow-to-four", 4)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, hook=hook)
            result = trainer.run()
            self.assertTrue(fired.wait(5))
            self.assertTrue(result.finished)
            self.assertEqual(result.final_workers, 4)
            # The already-dispatched window keeps three members; the next group has four.
            ready = group_ready_events(root)
            self.assertEqual([len(event.detail["members"]) for event in ready], [3, 4])
            resized = resize_events(root)
            self.assertEqual(len(resized), 1)
            self.assertEqual(resized[0].detail["workers"], 4)
            self.assertEqual(resized[0].detail["prior_workers"], 3)
            self.assertTrue(resized[0].detail["group_restarted"])
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_resize_can_shrink_and_grow_across_separate_boundaries(self):
        stages = []
        holder = {}

        def hook(event):
            trainer = holder.get("trainer")
            if trainer is None or event.boundary != Boundary.HEAD_PUBLISHED:
                return
            generation = event.generation
            if generation == 1 and not any(item[0] == "shrink" for item in stages):
                stages.append(("shrink", generation))
                trainer.request_resize("shrink", 2)
            elif generation == 3 and not any(item[0] == "grow" for item in stages):
                stages.append(("grow", generation))
                trainer.request_resize("grow", 4)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, workers=3, hook=hook)
            holder["trainer"] = trainer
            result = trainer.run()
            self.assertEqual([item[0] for item in stages], ["shrink", "grow"])
            self.assertEqual(result.final_workers, 4)
            widths = [event.detail["workers"] for event in resize_events(root)]
            self.assertEqual(widths, [2, 4])
            ready = group_ready_events(root)
            self.assertEqual([len(event.detail["members"]) for event in ready], [3, 2, 4])
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_identical_resize_retry_does_not_rebuild_group(self):
        submitted = ThreadEvent()

        def hook(event):
            if event.boundary == Boundary.SHARDS_SENT and not submitted.is_set():
                submitted.set()
                first = trainer.request_resize("same-width", 3)
                duplicate = trainer.request_resize("same-width", 3)
                self.assertTrue(first.applied and not first.duplicated)
                self.assertTrue(duplicate.duplicated)
                self.assertFalse(duplicate.applied)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, workers=3, hook=hook)
            result = trainer.run()
            self.assertTrue(submitted.wait(5))
            self.assertEqual(result.final_workers, 3)
            resized = resize_events(root)
            self.assertEqual(len(resized), 1)
            self.assertFalse(resized[0].detail["group_restarted"])
            # No additional group was started for the no-op resize.
            self.assertEqual(len(group_ready_events(root)), 1)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_conflicting_resize_retry_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root)
            trainer.request_resize("contested", 4)
            with self.assertRaisesRegex(Conflict, "contested"):
                trainer.request_resize("contested", 2)
            # The run still applies the original target of four workers.
            result = trainer.run()
            self.assertEqual(result.final_workers, 4)
            self.assertEqual(resize_events(root)[0].detail["workers"], 4)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_resize_before_first_window_starts_group_at_new_width(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, workers=4)
            receipt = trainer.request_resize("start-at-two", 2)
            self.assertTrue(receipt.applied)
            result = trainer.run()
            self.assertEqual(result.final_workers, 2)
            resized = resize_events(root)
            self.assertEqual(len(resized), 1)
            self.assertFalse(resized[0].detail["group_restarted"])
            ready = group_ready_events(root)
            self.assertEqual([len(event.detail["members"]) for event in ready], [2])
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))

    def test_resized_group_resumes_from_committed_cursor_without_duplicate_tickets(self):
        fired = ThreadEvent()

        def hook(event):
            if event.boundary == Boundary.SHARDS_SENT and not fired.is_set():
                fired.set()
                trainer.request_resize("to-two", 2)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, workers=3, hook=hook)
            result = trainer.run()
            self.assertTrue(fired.wait(5))
            store = SnapshotStore(root)
            # The resize is recorded at generation 1, the last window committed by the old group.
            first_resize = resize_events(root)[0]
            self.assertEqual(first_resize.detail["generation"], 1)
            # The second group epoch starts from that committed HEAD, covering every later ticket.
            ready = group_ready_events(root)
            self.assertEqual([event.detail["generation"] for event in ready], [0, 1])
            self.assertEqual(result.final_workers, 2)
            # The dense reference would fail if any ticket were executed twice or skipped.
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))

    def test_resize_waits_while_faulted_window_replays_with_shrunk_group(self):
        killed = []
        requested = ThreadEvent()

        def hook(event):
            detail = event.details or {}
            if event.boundary == Boundary.CONTRIBUTION and detail.get("kind") == "bucket" and not killed:
                killed.append(event.group_epoch)
                event.terminate(event.rank)
            if event.boundary == Boundary.SHARDS_SENT and not requested.is_set():
                requested.set()
                trainer.request_resize("grow-after-fault", 4)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = self._trainer(root, workers=3, hook=hook)
            report = trainer.run()
            self.assertTrue(requested.wait(5))
            self.assertEqual(killed, [1])
            self.assertGreaterEqual(report.reformations, 1)
            # The faulted window replays with the shrunken group; the resize then starts a new group.
            ready = group_ready_events(root)
            self.assertEqual(
                [(event.detail["group"], len(event.detail["members"])) for event in ready],
                [(1, 3), (2, 2), (3, 4)],
            )
            # The resize is applied only after the faulted window commits at generation 0.
            resized = resize_events(root)
            self.assertEqual(len(resized), 1)
            self.assertEqual(resized[0].detail["generation"], 1)
            self.assertEqual(report.final_workers, 4)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(root)))


if __name__ == "__main__":
    unittest.main()
