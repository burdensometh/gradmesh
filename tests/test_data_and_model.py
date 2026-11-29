from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.reference import finite_difference, reference_window
from gradmesh.codec import decode
from gradmesh.data import Cursor, Sample, ShardLedger, WindowPlanner, open_dataset, write_dataset
from gradmesh.data.plan import contiguous_loads, ticket_load
from gradmesh.errors import Invalid
from gradmesh.trainer.model import Kernel, ModelSpec
from gradmesh.trainer.state import Optimizer, TrainingState

from support import DEMO, settings, write_fixture


class LoadBalancedShardTests(unittest.TestCase):
    def _skew_dataset(self, root):
        rows = (
            Sample(f"heavy-{index}", tuple((column, 0.5) for column in range(6)), 1.0, 1.0)
            for index in range(3)
        )
        light = tuple(
            Sample(f"light-{index}", ((0, 0.25),), 0.5, 1.0)
            for index in range(3)
        )
        skipped = tuple(
            Sample(f"skip-{index}", tuple((column, 0.1) for column in range(6)), 0.0, 0.0)
            for index in range(2)
        )
        write_dataset(root, label="skewed", width=6, samples=(*rows, *light, *skipped))
        return open_dataset(root)

    def test_partitions_cover_every_ticket_once_with_unique_ownership(self):
        with TemporaryDirectory() as directory:
            dataset = self._skew_dataset(Path(directory) / "data")
            planner = WindowPlanner(dataset, seed=3, epochs=1, window=8, microbatch=8)
            window = planner.plan(Cursor())
            for ranks in (1, 2, 3, 4):
                with self.subTest(ranks=ranks):
                    shards = ShardLedger(dataset).assign(window.tickets, ranks)
                    self.assertEqual([shard.rank for shard in shards], list(range(ranks)))
                    owners = [ticket.ordinal for shard in shards for ticket in shard.tickets]
                    self.assertEqual(sorted(owners), sorted(ticket.ordinal for ticket in window.tickets))
                    self.assertEqual(len(owners), len(set(owners)))
                    self.assertEqual(
                        sum(shard.active_samples for shard in shards),
                        sum(weight > 0 for weight in (1.0,) * 6),
                    )

    def test_heaviest_rank_load_is_balanced_and_beats_contiguous_split(self):
        with TemporaryDirectory() as directory:
            dataset = self._skew_dataset(Path(directory) / "data")
            planner = WindowPlanner(dataset, seed=3, epochs=1, window=8, microbatch=8)
            tickets = planner.plan(Cursor()).tickets
            expected = {2: [12, 9], 3: [7, 7, 7]}
            for ranks in (2, 3):
                with self.subTest(ranks=ranks):
                    shards = ShardLedger(dataset).assign(tickets, ranks)
                    balanced = [shard.effective_features for shard in shards]
                    legacy = contiguous_loads(dataset, tickets, ranks)
                    self.assertEqual(balanced, expected[ranks])
                    self.assertEqual(sum(balanced), sum(legacy))
                    self.assertLess(max(balanced), max(legacy))
                    # Total effective work is the 3*6 heavy + 3 light features.
                    self.assertEqual(sum(balanced), 21)

    def test_zero_weight_samples_carry_no_load_but_stay_owned(self):
        with TemporaryDirectory() as directory:
            dataset = self._skew_dataset(Path(directory) / "data")
            planner = WindowPlanner(dataset, seed=3, epochs=1, window=8, microbatch=8)
            tickets = planner.plan(Cursor()).tickets
            shards = ShardLedger(dataset).assign(tickets, 3)
            skip_tickets = [ticket for ticket in tickets if ticket.sample_id.startswith("skip-")]
            self.assertTrue(skip_tickets)
            for ticket in skip_tickets:
                self.assertEqual(ticket_load(dataset, ticket), 0)
            # Zero-weight tickets still have exactly one owner each.
            owned_skips = [
                ticket for shard in shards for ticket in shard.tickets
                if ticket.sample_id.startswith("skip-")
            ]
            self.assertEqual(sorted(t.sample_id for t in owned_skips),
                             sorted(t.sample_id for t in skip_tickets))
            # Effective load ignores their features even though features are counted raw.
            for shard in shards:
                raw = sum(len(dataset.records[t.sample_id].features) for t in shard.tickets)
                self.assertLessEqual(shard.effective_features, raw)

    def test_assignment_is_deterministic_and_input_order_invariant(self):
        with TemporaryDirectory() as directory:
            dataset = self._skew_dataset(Path(directory) / "data")
            planner = WindowPlanner(dataset, seed=3, epochs=1, window=8, microbatch=8)
            tickets = planner.plan(Cursor()).tickets
            ledger = ShardLedger(dataset)
            first = ledger.assign(tickets, 3)
            second = ShardLedger(dataset).assign(tickets, 3)
            self.assertEqual(first, second)
            # A different tuple order over the same ticket set yields identical ownership.
            reordered = tuple(reversed(tickets))
            again = ledger.assign(reordered, 3)
            mapping = {
                ticket.sample_id: shard.rank
                for shard in again for ticket in shard.tickets
            }
            for shard in first:
                for ticket in shard.tickets:
                    self.assertEqual(mapping[ticket.sample_id], shard.rank)

    def test_same_inputs_and_width_give_same_partition_across_ledgers(self):
        dataset = open_dataset(DEMO)
        planner = WindowPlanner(dataset, seed=7, epochs=1, window=6, microbatch=3)
        tickets = planner.plan(Cursor()).tickets
        left = ShardLedger(dataset).assign(tickets, 4)
        right = ShardLedger(dataset).assign(tickets, 4)
        self.assertEqual(
            [(shard.rank, tuple(t.ordinal for t in shard.tickets)) for shard in left],
            [(shard.rank, tuple(t.ordinal for t in shard.tickets)) for shard in right],
        )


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
                allocations = ShardLedger(dataset).assign(micro, 4)
                self.assertEqual([shard.rank for shard in allocations], [0, 1, 2, 3])
                # Every ticket keeps exactly one owner; ownership order is no longer contiguous.
                self.assertEqual(
                    sorted(ticket.ordinal for shard in allocations for ticket in shard.tickets),
                    sorted(ticket.ordinal for ticket in micro),
                )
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
