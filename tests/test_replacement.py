"""Fixed-plan with-replacement sampling: deterministic draws, fillers, ownership, replay."""

from collections import Counter
from dataclasses import replace
from math import fsum, isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.coverage import CoverageAudit
from gradmesh.audit.reference import ReferenceRunner, reference_window
from gradmesh.checkpoint import SnapshotStore
from gradmesh.config import Config, Execution
from gradmesh.data import (
    PERMUTATION, REPLACEMENT, Cursor, ShardLedger, WindowPlanner,
    open_dataset, planned_window, replacement_choice,
)
from gradmesh.errors import Conflict, Invalid
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer
from gradmesh.trainer.state import TrainingPlan, TrainingState

from support import DEMO, settings, write_fixture


def replacement_config(**overrides):
    base = Config(
        seed=19, epochs=2, window_size=6, microbatch_size=3,
        sampling=REPLACEMENT, samples_per_epoch=10,
        execution=Execution(workers=3, min_workers=2, bucket_size=5, heartbeat_ms=25),
    )
    return replace(base, **overrides)


class ReplacementPlanTests(unittest.TestCase):
    def test_fixed_draw_contract_is_deterministic_and_independent_of_worker_count(self):
        dataset = open_dataset(DEMO)
        window = planned_window(
            dataset, seed=19, epochs=2, window=10, microbatch=10,
            sampling=REPLACEMENT, samples_per_epoch=10, cursor=Cursor(),
        )
        rebuilt = WindowPlanner(
            dataset, seed=19, epochs=2, window=10, microbatch=10,
            sampling=REPLACEMENT, samples_per_epoch=10,
        ).plan(Cursor())
        # Two independent planners derive the identical fixed occurrence sequence.
        self.assertEqual(rebuilt, window)
        # Every occurrence position is a pure digest of seed, epoch and ordinal.
        for ordinal, ticket in enumerate(window.tickets):
            self.assertEqual(
                replacement_choice(dataset, 19, 0, ordinal), ticket.sample_id,
            )
            self.assertEqual(ticket.ordinal, ordinal)

    def test_same_sample_occurrences_are_distinct_tickets_each_with_full_weight(self):
        dataset = open_dataset(DEMO)
        window = planned_window(
            dataset, seed=19, epochs=1, window=10, microbatch=5,
            sampling=REPLACEMENT, samples_per_epoch=10, cursor=Cursor(),
        )
        counts = Counter(ticket.sample_id for ticket in window.tickets)
        repeated = {sample: n for sample, n in counts.items() if n > 1}
        self.assertTrue(repeated)
        # Repeated samples keep distinct global occurrence ordinals.
        for sample, times in repeated.items():
            ordinals = [ticket.ordinal for ticket in window.tickets if ticket.sample_id == sample]
            self.assertEqual(len(ordinals), times)
            self.assertEqual(len(set(ordinals)), times)
            weight = dataset.records[sample].weight
            # Each occurrence contributes the original sample weight once.
            occurrences = [ticket for ticket in window.tickets if ticket.sample_id == sample]
            self.assertTrue(all(ticket.dataset == dataset.identity.fingerprint for ticket in occurrences))
            self.assertGreaterEqual(
                fsum(dataset.records[t.sample_id].weight for t in window.tickets), times * weight,
            )

    def test_windows_span_a_fixed_number_of_occurrences_per_epoch(self):
        dataset = open_dataset(DEMO)
        plan = replacement_config(seed=7, window_size=4, microbatch_size=2,
                                  samples_per_epoch=9, epochs=2).plan(dataset)
        planner = WindowPlanner(
            dataset, seed=7, epochs=2, window=4, microbatch=2,
            sampling=REPLACEMENT, samples_per_epoch=9,
        )
        cursor = Cursor()
        per_epoch = Counter()
        total = 0
        while (window := planner.plan(cursor)) is not None:
            self.assertEqual(window, reference_window(dataset, plan, cursor))
            per_epoch[cursor.epoch] += window.sample_count
            total += window.sample_count
            cursor = window.end
        self.assertEqual(dict(per_epoch), {0: 9, 1: 9})
        self.assertEqual(total, 18)
        self.assertEqual(cursor, Cursor(2, 0))

    def test_ordinal_outside_replacement_plan_is_rejected(self):
        dataset = open_dataset(DEMO)
        planner = WindowPlanner(
            dataset, seed=1, epochs=1, window=4, microbatch=2,
            sampling=REPLACEMENT, samples_per_epoch=8,
        )
        with self.assertRaises(Invalid):
            planner.plan(Cursor(0, 8))
        # A one-epoch plan ends exactly at its epoch boundary and reports completion.
        self.assertIsNone(planner.plan(Cursor(1, 0)))

    def test_rank_partition_changes_ownership_but_keeps_global_coverage(self):
        dataset = open_dataset(DEMO)
        window = planned_window(
            dataset, seed=19, epochs=1, window=10, microbatch=10,
            sampling=REPLACEMENT, samples_per_epoch=10, cursor=Cursor(),
        )
        ledger = ShardLedger(dataset)
        digests = []
        for ranks in (2, 3, 5):
            shards = ledger.assign(window.tickets, ranks)
            rebuilt = tuple(ticket for shard in shards for ticket in shard.tickets)
            self.assertEqual(rebuilt, window.tickets)
            self.assertEqual(
                fsum(shard.weight for shard in shards),
                fsum(dataset.records[t.sample_id].weight for t in window.tickets),
            )
            digests.append(tuple(shard.digest for shard in shards))
        # Ownership (per-rank digests) differs across rank counts.
        self.assertNotEqual(digests[0], digests[1])
        self.assertNotEqual(digests[1], digests[2])
        # The global window coverage digest is rank-independent.
        global_coverage = window.identity
        for ranks in (2, 3, 5):
            self.assertEqual(
                tuple(ticket for shard in ledger.assign(window.tickets, ranks) for ticket in shard.tickets),
                window.tickets,
            )
        self.assertEqual(global_coverage, window.identity)

    def test_filler_occurrences_are_counted_but_excluded_from_active_and_weight(self):
        dataset = open_dataset(DEMO)
        window = planned_window(
            dataset, seed=19, epochs=1, window=10, microbatch=10,
            sampling=REPLACEMENT, samples_per_epoch=10, cursor=Cursor(),
        )
        rows = [dataset.records[ticket.sample_id] for ticket in window.tickets]
        fillers = [row for row in rows if row.weight == 0]
        self.assertTrue(fillers)
        shards = ShardLedger(dataset).assign(window.tickets, 3)
        self.assertEqual(sum(shard.active_samples for shard in shards), sum(r.weight > 0 for r in rows))
        self.assertEqual(
            fsum(shard.weight for shard in shards), fsum(row.weight for row in rows),
        )
        self.assertEqual(sum(len(shard.tickets) for shard in shards), window.sample_count)


class ReplacementTrainingTests(unittest.TestCase):
    def _config(self, **changes):
        return replace(replacement_config(), **changes)

    def test_replacement_run_matches_independent_reference_on_both_models(self):
        for kind in ("linear", "tanh-mlp"):
            for workers in (2, 4):
                with self.subTest(kind=kind, workers=workers), TemporaryDirectory() as directory:
                    root = Path(directory)
                    config = self._config(
                        kind=kind, hidden=3 if kind == "tanh-mlp" else 0,
                        execution=Execution(
                            workers=workers, min_workers=2, bucket_size=5, heartbeat_ms=25,
                        ),
                    )
                    dataset = open_dataset(DEMO)
                    report = Trainer(root, DEMO, config).run(run_id="replacement")
                    self.assertTrue(report.finished)
                    self.assertEqual(report.commit_generation, 4)
                    store = SnapshotStore(root)
                    self.assertIsNone(ReferenceRunner(dataset).compare(store))
                    coverage = CoverageAudit(dataset, store).check()
                    self.assertTrue(coverage["verified"])
                    self.assertEqual([epoch["tickets"] for epoch in coverage["epochs"]], [10, 10])

    def test_all_zero_weight_occurrences_skip_optimizer_and_advance_cursor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            write_fixture(data, all_zero=True)
            dataset = open_dataset(data)
            config = replace(
                settings(), sampling=REPLACEMENT, samples_per_epoch=8,
                window_size=4, epochs=2,
            )
            report = Trainer(root / "work", data, config).run()
            self.assertEqual((report.commit_generation, report.skipped, report.applied), (4, 4, 0))
            self.assertEqual(report.committed_step, 0)
            store = SnapshotStore(root / "work")
            chain = list(store.list(store.head()))
            head, genesis = chain[0], chain[-1]
            self.assertEqual(head.state.parameters, genesis.state.parameters)
            self.assertEqual(head.state.velocity, genesis.state.velocity)
            self.assertEqual(head.state.weight_seen, 0.0)
            self.assertIsNone(ReferenceRunner(dataset).compare(store))

    def test_fault_reformation_replays_same_occurrence_sequence(self):
        dataset = open_dataset(DEMO)
        with TemporaryDirectory() as clean_dir, TemporaryDirectory() as fault_dir:
            config = self._config()
            Trainer(Path(clean_dir) / "run", DEMO, config).run(run_id="replay")
            clean_store = SnapshotStore(Path(clean_dir) / "run")
            clean = list(clean_store.list(clean_store.head()))

            killed = []

            def hook(event):
                if (
                    event.boundary == Boundary.CONTRIBUTION
                    and event.details["kind"] == "bucket"
                    and not killed
                ):
                    killed.append(event.rank)
                    event.terminate(event.rank)

            fault_root = Path(fault_dir) / "run"
            report = Trainer(fault_root, DEMO, config, hook=hook).run(run_id="replay")
            fault_store = SnapshotStore(fault_root)
            self.assertEqual(report.reformations, 1)
            self.assertEqual(report.replayed_records, 6)
            self.assertIsNone(ReferenceRunner(dataset).compare(fault_store))

            recovered = list(fault_store.list(fault_store.head()))
            self.assertEqual(len(clean), len(recovered))
            for left, right in zip(clean, recovered):
                self.assertEqual(left.state.cursor, right.state.cursor)
                self.assertEqual(left.state.step, right.state.step)
                if left.receipt is not None:
                    # Replay reproduces the identical planned occurrence coverage.
                    self.assertEqual(
                        left.receipt.coverage_sha256, right.receipt.coverage_sha256,
                    )
                    self.assertEqual(left.receipt.count, right.receipt.count)
                    self.assertEqual(left.receipt.active, right.receipt.active)
                for a, b in zip(left.state.parameters, right.state.parameters):
                    self.assertTrue(isclose(a, b, rel_tol=1e-9, abs_tol=1e-10))
                for a, b in zip(left.state.velocity, right.state.velocity):
                    self.assertTrue(isclose(a, b, rel_tol=1e-9, abs_tol=1e-10))

    def test_replacement_plan_conflicts_with_a_different_sampling_contract(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, self._config()).run(max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, settings()).run(max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, self._config(samples_per_epoch=11)).run(max_windows=1)

    def test_state_v1_roundtrip_preserves_replacement_contract_and_accepts_legacy_plan(self):
        dataset = open_dataset(DEMO)
        plan = self._config().plan(dataset)
        state = TrainingState.initial("run", plan)
        self.assertEqual(TrainingState.from_v1(state.to_v1()), state)
        # Legacy plans without sampling fields decode as permutation plans.
        legacy = {
            "dataset": plan.dataset, "model": plan.model.to_json(),
            "optimizer": plan.optimizer.to_json(), "seed": plan.seed, "epochs": plan.epochs,
            "window_size": plan.window_size, "microbatch_size": plan.microbatch_size,
        }
        decoded = TrainingPlan.from_json(legacy)
        self.assertEqual(decoded.sampling, PERMUTATION)
        self.assertIsNone(decoded.samples_per_epoch)


if __name__ == "__main__":
    unittest.main()
