from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.reference import finite_difference, reference_window
from gradmesh.codec import decode
from gradmesh.data import Cursor, ShardLedger, WindowPlanner, open_dataset
from gradmesh.errors import Invalid
from gradmesh.trainer.model import Kernel, ModelSpec
from gradmesh.trainer.state import Optimizer, TrainingState

from support import DEMO, settings, write_fixture


class DataTests(unittest.TestCase):
    def test_native_bundle_and_identity_rejects_corruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            identity = write_fixture(root)
            self.assertEqual(open_dataset(root).identity, identity)
            raw_path = root / "records.v1.jsonl"
            raw_path.write_bytes(raw_path.read_bytes() + b" ")
            with self.assertRaisesRegex(Invalid, "manifest"):
                open_dataset(root)

    def test_roundtrip_fixture_identity_and_epoch_order(self):
        dataset = open_dataset(DEMO)
        raw = (DEMO / "records.v1.jsonl").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), dataset.identity.records_sha256)
        plan = settings().plan(dataset)
        planner = WindowPlanner(dataset, seed=plan.seed, epochs=plan.epochs, window=4, microbatch=2)
        count_by_epoch = Counter()
        cursor = Cursor()
        while (window := planner.plan(cursor)) is not None:
            self.assertEqual(window, reference_window(dataset, plan, cursor))
            for micro in window.microbatches:
                allocations = ShardLedger().assign(micro, 4, dataset)
                self.assertEqual([shard.rank for shard in allocations], [0, 1, 2, 3])
                self.assertEqual(tuple(ticket for shard in allocations for ticket in shard.tickets), micro)
                self.assertTrue(any(not shard.tickets for shard in allocations))
            count_by_epoch[cursor.epoch] += window.sample_count
            cursor = window.end
        self.assertEqual(count_by_epoch, {0: 13, 1: 13})

    def test_bad_cursor_and_duplicate_fields(self):
        planner = WindowPlanner(open_dataset(DEMO), seed=1, epochs=2, window=6, microbatch=3)
        for cursor in (Cursor(2, 1), Cursor(1, 13), Cursor(3, 0)):
            with self.assertRaises(Invalid):
                planner.plan(cursor)
        with self.assertRaises(Invalid):
            decode(b'{"x":1,"x":2}')


class KernelTests(unittest.TestCase):
    def test_workers_cpu_kernel_matches_finite_difference_for_both_models(self):
        sample = next(row for row in open_dataset(DEMO).records.values() if row.weight > 0)
        for spec in (ModelSpec("linear", 5), ModelSpec("tanh-mlp", 5, 4)):
            with self.subTest(model=spec.kind):
                start = tuple((i % 5 - 2) / 5 for i in range(spec.parameter_count))
                actual = Kernel(spec, start).evaluate(sample)
                reference = finite_difference(spec, start, sample)
                for observed, wanted in zip(actual.values, reference, strict=True):
                    self.assertAlmostEqual(observed, wanted, places=8)

    def test_state_updates_momentum_and_zero_weight_keeps_it(self):
        plan = settings().plan(open_dataset(DEMO))
        state = TrainingState.initial("run", plan)
        gradient = (2.0,) * len(state.parameters)
        point = Optimizer.apply(state, Cursor(0, 4), 1.5, gradient)
        self.assertEqual(point.velocity, gradient)
        self.assertTrue(all(value == -0.1 for value in point.parameters))
        held = Optimizer.apply(point, Cursor(0, 6), 0, (0.0,) * len(state.parameters))
        self.assertEqual(held.step, 1)
        self.assertEqual(held.velocity, point.velocity)
        self.assertEqual(held.weight_seen, 1.5)
        self.assertEqual(TrainingState.from_v1(held.to_v1()), held)
