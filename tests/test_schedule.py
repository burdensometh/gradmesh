from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.precision import PrecisionReference
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.config import Config
from gradmesh.data import Cursor, Sample, WindowPlanner, open_dataset, write_dataset
from gradmesh.errors import Invalid
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer
from gradmesh.trainer.state import Optimizer, OptimizerSpec, ScheduleTier, TrainingState

from support import DEMO, ROOT, settings, write_fixture


def scheduled(rate=0.05, *tiers):
    return OptimizerSpec(rate, 0.8, tuple(ScheduleTier(threshold, value) for threshold, value in tiers))


class ScheduleValidationTests(unittest.TestCase):
    def test_tier_selection_uses_the_weight_committed_before_the_window(self):
        policy = scheduled(0.1, (2.0, 0.05), (5.0, 0.01))
        self.assertEqual(
            [policy.rate_for(value) for value in (0.0, 1.99, 2.0, 4.99, 5.0, 8.0)],
            [0.1, 0.1, 0.05, 0.05, 0.01, 0.01],
        )

    def test_optimizer_switches_only_after_the_crossing_window_is_committed(self):
        plan = settings(optimizer=scheduled(0.1, (2.0, 0.05))).plan(open_dataset(DEMO))
        state = TrainingState.initial("run", plan)
        gradient = (1.0,) * len(state.parameters)
        crossing = Optimizer.apply(state, Cursor(0, 4), 2.0, gradient)
        # The window that reaches the threshold still used the base rate.
        self.assertTrue(all(value == -0.1 for value in crossing.parameters))
        self.assertEqual(crossing.weight_seen, 2.0)
        next_window = Optimizer.apply(crossing, Cursor(0, 8), 1.0, gradient)
        self.assertAlmostEqual(next_window.parameters[0], -0.1 - 0.05 * 1.8)
        self.assertEqual(next_window.parameters[0], crossing.parameters[0] - 0.05 * (0.8 + gradient[0]))
        self.assertEqual(TrainingState.from_v1(next_window.to_v1()), next_window)

    def test_zero_weight_window_consumes_no_weight_and_keeps_the_tier(self):
        plan = settings(optimizer=scheduled(0.1, (2.0, 0.05))).plan(open_dataset(DEMO))
        state = TrainingState.initial("run", plan)
        gradient = (1.0,) * len(state.parameters)
        first = Optimizer.apply(state, Cursor(0, 4), 2.0, gradient)
        held = Optimizer.apply(first, Cursor(0, 8), 0.0, (0.0,) * len(state.parameters))
        self.assertEqual(held.weight_seen, 2.0)
        self.assertEqual(held.step, 1)
        self.assertEqual(held.parameters, first.parameters)
        self.assertEqual(held.plan.optimizer.rate_for(held.weight_seen), 0.05)

    def test_schedule_rejects_descending_thresholds_and_negative_rates(self):
        for spec in (
            (0.1, 0.8, (ScheduleTier(2.0, 0.05), ScheduleTier(2.0, 0.01))),
            (0.1, 0.8, (ScheduleTier(3.0, 0.05), ScheduleTier(2.0, 0.01))),
            (-0.1, 0.8, ()),
        ):
            with self.subTest(spec=spec), self.assertRaises(Invalid):
                OptimizerSpec(*spec)
        for threshold, rate in ((-1.0, 0.05), (1.0, -0.05)):
            with self.subTest(threshold=threshold, rate=rate), self.assertRaises(Invalid):
                ScheduleTier(threshold, rate)

    def test_toml_schedule_round_trips_through_the_plan(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scheduled.toml"
            path.write_text(
                '[training]\nkind = "linear"\nseed = 7\nepochs = 2\nwindow_size = 4\nmicrobatch_size = 2\n'
                '[optimizer]\nlearning_rate = 0.08\nmomentum = 0.5\n'
                '[[optimizer.schedule]]\nthreshold = 4.5\nlearning_rate = 0.04\n'
                '[[optimizer.schedule]]\nthreshold = 9.0\nlearning_rate = 0.01\n',
                encoding="utf-8",
            )
            config = Config.load(path)
            self.assertEqual(config.optimizer, OptimizerSpec(0.08, 0.5, (ScheduleTier(4.5, 0.04), ScheduleTier(9.0, 0.01))))
            plan = config.plan(open_dataset(DEMO))
            self.assertEqual(plan.optimizer, config.optimizer)
            self.assertEqual(plan.optimizer.to_json()["schedule"][-1]["learning_rate"], 0.01)

    def test_constant_v1_optimizer_keeps_its_wire_shape_and_results(self):
        stock = SnapshotStore(ROOT / "fixtures/continued")
        plan = stock.open().state.plan
        self.assertEqual(plan.optimizer.schedule, ())
        self.assertNotIn("schedule", plan.optimizer.to_json())
        self.assertEqual(plan.optimizer.rate_for(0.0), plan.optimizer.rate)
        self.assertEqual(plan.optimizer.rate_for(1_000.0), plan.optimizer.rate)
        self.assertEqual({row.receipt["learning_rate"] for row in ReceiptReader(stock).follow()}, {0.07})
        self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(stock))


class ScheduleTrainingTests(unittest.TestCase):
    def test_committed_receipts_record_the_rate_used_for_each_window(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = settings(optimizer=scheduled(0.1, (5.5, 0.05), (20.5, 0.02)))
            report = Trainer(root, DEMO, config).run(run_id="schedule")
            store = SnapshotStore(root)
            reader = ReceiptReader(store)
            self.assertEqual(report.commit_generation, 8)
            rows = list(reader.follow())
            # DEMO window weights are 5.5, 4, 3, 0.5, 4, 3.5, 4.5, 1, so the committed
            # weight before each window is 0, 5.5, 9.5, 12.5, 13, 17, 20.5, 25.
            self.assertEqual(
                [(row.receipt["weight"], row.receipt["learning_rate"]) for row in rows],
                [
                    (5.5, 0.1), (4.0, 0.05), (3.0, 0.05), (0.5, 0.05),
                    (4.0, 0.05), (3.5, 0.05), (4.5, 0.02), (1.0, 0.02),
                ],
            )
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
            self.assertIsNone(PrecisionReference(open_dataset(DEMO), precision=64).compare(store))

    def test_failed_attempt_replays_the_same_tier_without_consuming_weight(self):
        killed = []

        def hook(event):
            if event.boundary == Boundary.CONTRIBUTION and event.generation == 2 and not killed:
                killed.append(event.rank)
                event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = settings(optimizer=scheduled(0.1, (3.0, 0.05)))
            clean_root = root / "clean"
            faulted_root = root / "faulted"
            baseline = Trainer(clean_root, DEMO, config).run(run_id="retry")
            faulted = Trainer(faulted_root, DEMO, config, hook=hook).run(run_id="retry")
            self.assertEqual(len(killed), 1)
            self.assertGreater(faulted.replayed_records, 0)
            self.assertEqual(faulted.reformations, 1)
            self.assertEqual(faulted.state_sha256, baseline.state_sha256)
            self.assertEqual(faulted.committed_step, baseline.committed_step)
            left = [(row.receipt["weight"], row.receipt["learning_rate"]) for row in ReceiptReader(SnapshotStore(clean_root)).follow()]
            right = [(row.receipt["weight"], row.receipt["learning_rate"]) for row in ReceiptReader(SnapshotStore(faulted_root)).follow()]
            self.assertEqual(left, right)
            # The first window consumed 5.5 weight; the retried second window keeps the
            # new tier and consumes its weight exactly once.
            self.assertEqual(right[0], (5.5, 0.1))
            self.assertEqual(right[1], (4.0, 0.05))
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(faulted_root)))

    def test_all_zero_window_neither_consumes_weight_nor_switches_tier(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            write_fixture(base)
            source = open_dataset(base)
            planner = WindowPlanner(source, seed=7, epochs=2, window=2, microbatch=1)
            windows = []
            cursor = Cursor()
            while (window := planner.plan(cursor)) is not None:
                windows.append(window)
                cursor = window.end
            skipped_ids = {ticket.sample_id for ticket in windows[3].tickets}
            rows = tuple(
                Sample(
                    label, row.features, row.target, 0.0 if label in skipped_ids else 1.0,
                )
                for label, row in source.records.items()
            )
            target = root / "zero-middle"
            write_dataset(target, label="native-test", width=2, samples=rows)
            data = open_dataset(target)
            windows = []
            cursor = Cursor()
            planner = WindowPlanner(data, seed=7, epochs=2, window=2, microbatch=1)
            while (window := planner.plan(cursor)) is not None:
                windows.append(window)
                cursor = window.end
            zero_indexes = [
                index for index, window in enumerate(windows)
                if not any(data.records[ticket.sample_id].weight for ticket in window.tickets)
            ]
            self.assertEqual(len(zero_indexes), 1)
            self.assertNotEqual(zero_indexes[0], 0)
            # Window weights are 2, 2, 2, 0, 2, 1, 2, 1 and the skip sits at index three.
            config = settings(window_size=2, microbatch_size=1, optimizer=scheduled(0.1, (8.0, 0.05)))
            report = Trainer(root / "work", target, config).run(run_id="zero-tier")
            self.assertEqual(report.committed_step, len(windows) - 1)
            self.assertEqual(report.skipped, 1)
            reader = ReceiptReader(SnapshotStore(root / "work"))
            receipts = list(reader.follow())
            self.assertEqual(len(receipts), len(windows))
            weight_seen = 0.0
            applied = 0
            for index, (window, row) in enumerate(zip(windows, receipts, strict=True)):
                weight = row.receipt["weight"]
                self.assertEqual(weight, sum(data.records[ticket.sample_id].weight for ticket in window.tickets))
                expected_rate = 0.1 if weight_seen < 8.0 else 0.05
                self.assertEqual(row.receipt["learning_rate"], expected_rate)
                if not weight:
                    self.assertEqual(index, zero_indexes[0])
                    self.assertEqual(row.receipt["kind"], "zero-weight-skip")
                    # The skip neither advances the cumulative weight nor the tier.
                    self.assertEqual(row.receipt["learning_rate"], 0.1)
                    self.assertEqual(weight_seen, 6.0)
                else:
                    self.assertEqual(row.receipt["kind"], "applied")
                    applied += 1
                weight_seen += weight
            self.assertEqual(applied, len(windows) - 1)
            self.assertIsNone(ReferenceRunner(data).compare(SnapshotStore(root / "work")))
            self.assertIsNone(PrecisionReference(data, precision=64).compare(SnapshotStore(root / "work")))


if __name__ == "__main__":
    unittest.main()
