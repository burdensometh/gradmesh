from dataclasses import replace
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest

from gradmesh.audit.reference import (
    ReferenceRunner, finite_difference, reference_window, sample_gradient,
)
from gradmesh.checkpoint import SnapshotStore
from gradmesh.config import Config
from gradmesh.data import Cursor, open_dataset
from gradmesh.errors import Conflict, Invalid
from gradmesh.trainer.engine import Trainer
from gradmesh.trainer.model import Kernel, LossSpec, ModelSpec
from gradmesh.trainer.state import Optimizer, TrainingState

from support import DEMO, ROOT, settings, write_fixture


class LossSpecTests(unittest.TestCase):
    def test_branches_meet_with_a_continuous_slope(self):
        loss = LossSpec("huber", 1.5)
        squared_value, squared_slope = loss.objective(1.5)
        linear_value, linear_slope = loss.objective(1.500000000000002)
        self.assertAlmostEqual(squared_value, linear_value, places=12)
        self.assertAlmostEqual(squared_slope, linear_slope, places=12)
        self.assertEqual(linear_slope, 1.5)
        # Inside the threshold the objective and slope stay quadratic.
        value, slope = loss.objective(0.8)
        self.assertAlmostEqual(value, 0.5 * 0.8**2)
        self.assertEqual(slope, 0.8)
        # Outside the threshold the objective is linear in the residual magnitude.
        for residual in (2.75, -2.75):
            value, slope = loss.objective(residual)
            self.assertAlmostEqual(value, 1.5 * (abs(residual) - 0.5 * 1.5))
            self.assertEqual(slope, 1.5 if residual > 0 else -1.5)
        # The negative side shares the same squared branch.
        value, slope = loss.objective(-0.8)
        self.assertAlmostEqual(value, 0.5 * 0.8**2)
        self.assertEqual(slope, -0.8)

    def test_validation_and_default_squared_roundtrip(self):
        with self.assertRaisesRegex(Invalid, "Huber threshold"):
            LossSpec("huber", 0.0)
        with self.assertRaisesRegex(Invalid, "squared loss"):
            LossSpec("squared", 1.0)
        with self.assertRaisesRegex(Invalid, "loss kind"):
            LossSpec("l1")
        self.assertEqual(LossSpec().to_json(), {"kind": "squared"})
        self.assertEqual(LossSpec.from_json({"kind": "squared"}), LossSpec())
        huber = LossSpec("huber", 0.25)
        self.assertEqual(LossSpec.from_json(huber.to_json()), huber)
        with self.assertRaisesRegex(Invalid, "squared loss"):
            LossSpec.from_json({"kind": "squared", "threshold": 0.25})
        with self.assertRaisesRegex(Invalid, "Huber"):
            LossSpec.from_json({"kind": "huber"})
        with self.assertRaisesRegex(Invalid, "loss kind"):
            LossSpec.from_json({"kind": "l1"})


class KernelHuberTests(unittest.TestCase):
    def test_kernel_huber_matches_finite_difference_for_both_models(self):
        sample = next(row for row in open_dataset(DEMO).records.values() if row.weight > 0)
        huber = LossSpec("huber", 0.4)
        for spec in (ModelSpec("linear", 5), ModelSpec("tanh-mlp", 5, 4)):
            with self.subTest(model=spec.kind):
                start = tuple((i % 5 - 2) / 5 for i in range(spec.parameter_count))
                actual = Kernel(spec, start, huber).evaluate(sample)
                reference = finite_difference(spec, start, sample, loss=huber)
                for observed, wanted in zip(actual.values, reference, strict=True):
                    self.assertAlmostEqual(observed, wanted, places=8)
                # The kernel still reports the weighted objective, not its derivative.
                _, expected_loss = sample_gradient(spec, start, sample, huber)
                self.assertAlmostEqual(actual.loss, expected_loss)

    def test_huber_clips_gradient_but_keeps_weighted_normalization(self):
        sample = next(row for row in open_dataset(DEMO).records.values() if row.weight > 0)
        spec = ModelSpec("linear", 5)
        start = tuple(3.0 for _ in range(spec.parameter_count))
        squared = Kernel(spec, start).evaluate(sample)
        huber = Kernel(spec, start, LossSpec("huber", 0.25)).evaluate(sample)
        residual = sum(
            start[column] * value for column, value in sample.features
        ) + start[-1] - sample.target
        self.assertGreater(abs(residual), 0.25)
        # A large residual reaches the linear branch: gradient magnitude is
        # capped relative to squared.
        self.assertLess(max(map(abs, huber.values)), max(map(abs, squared.values)))
        # Global normalization still divides by the actual sample weight.
        expected_gradient, _ = sample_gradient(spec, start, sample, LossSpec("huber", 0.25))
        for observed, wanted in zip(huber.values, expected_gradient, strict=True):
            self.assertAlmostEqual(observed, wanted)

    def test_zero_weight_samples_are_skipped_under_huber(self):
        sample = replace(next(iter(open_dataset(DEMO).records.values())), weight=0.0)
        kernel = Kernel(ModelSpec("linear", 5), (0.0,) * 6, LossSpec("huber", 0.5))
        result = kernel.evaluate(sample)
        self.assertEqual(result.loss, 0.0)
        self.assertTrue(not any(result.values))


class HuberTrainingTests(unittest.TestCase):
    def test_huber_run_is_reference_equivalent_for_both_models_and_worker_counts(self):
        for kind in ("linear", "tanh-mlp"):
            for workers in (2, 4):
                with self.subTest(kind=kind, workers=workers), TemporaryDirectory() as directory:
                    root = Path(directory)
                    config = settings(workers=workers, kind=kind, loss=LossSpec("huber", 0.75))
                    result = Trainer(root, DEMO, config).run(run_id="huber")
                    self.assertTrue(result.finished)
                    reference = ReferenceRunner(open_dataset(DEMO))
                    self.assertIsNone(reference.compare(SnapshotStore(root)))
                    # The objective kind and threshold survive in every committed state.
                    for snapshot in SnapshotStore(root).list():
                        self.assertEqual(snapshot.state.plan.loss, LossSpec("huber", 0.75))
                        payload = snapshot.state.to_v1()["plan"]
                        self.assertEqual(payload["loss"], {"kind": "huber", "threshold": 0.75})
                    applied = [
                        snap for snap in SnapshotStore(root).list()
                        if snap.receipt and snap.receipt.weight
                    ]
                    self.assertTrue(applied)

    def test_huber_loss_is_recorded_before_each_update_and_normalized_by_weight(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            huber = LossSpec("huber", 0.6)
            config = settings(loss=huber)
            Trainer(root, DEMO, config).run(run_id="huber")
            dataset = open_dataset(DEMO)
            store = SnapshotStore(root)
            head = store.head()
            chain = []
            mark = head
            while mark is not None:
                chain.append(mark)
                mark = store.manifest(mark).parent
            state = store.open(chain[-1]).state
            for mark in reversed(chain[:-1]):
                snapshot = store.open(mark)
                window = reference_window(dataset, state.plan, state.cursor)
                self.assertIsNotNone(window)
                receipt = snapshot.receipt
                weight = fsum(dataset.records[ticket.sample_id].weight for ticket in window.tickets)
                if not weight:
                    self.assertIsNone(receipt.loss)
                    self.assertEqual(receipt.kind, "zero-weight-skip")
                else:
                    terms = [
                        sample_gradient(state.plan.model, state.parameters,
                                        dataset.records[ticket.sample_id], huber)[1]
                        for ticket in window.tickets
                        if dataset.records[ticket.sample_id].weight > 0
                    ]
                    self.assertAlmostEqual(receipt.loss, fsum(terms) / weight)
                state = snapshot.state

    def test_zero_weight_huber_windows_skip_the_optimizer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            write_fixture(data, all_zero=True)
            config = settings(loss=LossSpec("huber", 0.5))
            report = Trainer(root / "work", data, config).run()
            self.assertEqual(report.committed_step, 0)
            self.assertEqual((report.commit_generation, report.skipped), (4, 4))
            store = SnapshotStore(root / "work")
            self.assertIsNone(ReferenceRunner(open_dataset(data)).compare(store))

    def test_huber_configuration_conflicts_with_a_squared_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, settings()).run(max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, settings(loss=LossSpec("huber", 0.5))).run(max_windows=1)

    def test_legacy_squared_snapshots_have_no_loss_field_and_still_verify(self):
        dataset = open_dataset(DEMO)
        stock = SnapshotStore(ROOT / "fixtures/continued")
        for snapshot in stock.list():
            self.assertEqual(snapshot.state.plan.loss, LossSpec())
            self.assertNotIn("loss", snapshot.state.to_v1()["plan"])
        self.assertIsNone(ReferenceRunner(dataset).compare(stock))

    def test_squared_snapshot_chain_resumes_training_in_legacy_format(self):
        dataset = open_dataset(DEMO)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = settings()
            Trainer(root, DEMO, config).run(max_windows=2)
            store = SnapshotStore(root)
            self.assertNotIn("loss", store.open().state.to_v1()["plan"])
            report = Trainer(root, DEMO, config).resume_verified(max_windows=1)
            self.assertEqual(report.committed_step, 3)
            self.assertNotIn("loss", store.open().state.to_v1()["plan"])
            self.assertEqual(store.open().state.plan.loss, LossSpec())
            self.assertIsNone(ReferenceRunner(dataset).compare(store))

    def test_huber_state_roundtrip_and_optimizer_uses_per_sample_derivative(self):
        config = settings(loss=LossSpec("huber", 0.9))
        state = TrainingState.initial("run", config.plan(open_dataset(DEMO)))
        restored = TrainingState.from_v1(state.to_v1())
        self.assertEqual(restored, state)
        self.assertEqual(restored.plan.loss, LossSpec("huber", 0.9))
        gradient = (2.0,) * len(state.parameters)
        point = Optimizer.apply(state, Cursor(0, 4), 1.5, gradient)
        self.assertEqual(point.velocity, gradient)
        self.assertTrue(all(value == -0.1 for value in point.parameters))


class HuberConfigTests(unittest.TestCase):
    def test_toml_loss_section_loads_and_rejects_bad_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "huber.toml"
            path.write_text('[loss]\nkind = "huber"\nthreshold = 0.35\n', encoding="utf-8")
            self.assertEqual(Config.load(path).loss, LossSpec("huber", 0.35))
            squared = Path(directory) / "squared.toml"
            squared.write_text('[loss]\nkind = "squared"\n', encoding="utf-8")
            self.assertEqual(Config.load(squared).loss, LossSpec())
            empty = Path(directory) / "empty.toml"
            empty.write_text('[training]\nkind = "linear"\n', encoding="utf-8")
            self.assertEqual(Config.load(empty).loss, LossSpec())
            missing = Path(directory) / "missing.toml"
            missing.write_text('[loss]\nkind = "huber"\n', encoding="utf-8")
            with self.assertRaisesRegex(Invalid, "Huber"):
                Config.load(missing)
            bad = Path(directory) / "bad.toml"
            bad.write_text('[loss]\nkind = "squared"\nthreshold = 0.1\n', encoding="utf-8")
            with self.assertRaisesRegex(Invalid, "squared loss"):
                Config.load(bad)
            unknown = Path(directory) / "unknown.toml"
            unknown.write_text('[loss]\nkind = "l1"\n', encoding="utf-8")
            with self.assertRaisesRegex(Invalid, "loss kind"):
                Config.load(unknown)


if __name__ == "__main__":
    unittest.main()
