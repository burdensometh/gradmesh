from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.checkpoint.transfer import export_checkpoint, import_checkpoint
from gradmesh.config import Config
from gradmesh.data import Cursor, open_dataset
from gradmesh.errors import Conflict, Corrupt, Invalid
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer
from gradmesh.trainer.state import EmaSpec, Optimizer, TrainingState

from support import DEMO, settings, write_fixture


def ema_settings(**overrides):
    return replace(settings(**overrides), ema=EmaSpec(0.75))


def expected_ema(chain, decay):
    """Independently replay the EMA view over a newest-first snapshot chain."""
    chronological = list(reversed(chain))
    ema = chronological[0].state.parameters
    values = {0: ema}
    for snapshot in chronological[1:]:
        if snapshot.receipt.weight:
            ema = tuple(
                decay * prior + (1.0 - decay) * value
                for prior, value in zip(ema, snapshot.state.parameters, strict=True)
            )
        values[snapshot.ref.generation] = ema
    return values


class EmaContractTests(unittest.TestCase):
    def test_decay_must_stay_in_half_open_unit_interval(self):
        for bad in (-0.1, 1.0, 2.0):
            with self.assertRaises(Invalid):
                EmaSpec(bad)

    def test_genesis_ema_copies_initial_parameters(self):
        dataset = open_dataset(DEMO)
        plan = ema_settings().plan(dataset)
        initial = TrainingState.initial("run", plan)
        self.assertIsNotNone(initial.ema)
        self.assertEqual(initial.ema, initial.parameters)
        self.assertEqual(TrainingState.from_v1(initial.to_v1()), initial)

    def test_state_ema_presence_must_agree_with_plan(self):
        dataset = open_dataset(DEMO)
        enabled = ema_settings().plan(dataset)
        disabled = settings().plan(dataset)
        parameters = enabled.model.initial_parameters(enabled.seed)
        zeros = (0.0,) * len(parameters)
        with self.assertRaises(Invalid):
            TrainingState("run", disabled, Cursor(), 0, 0.0, parameters, zeros, parameters)
        with self.assertRaises(Invalid):
            TrainingState("run", enabled, Cursor(), 0, 0.0, parameters, zeros, None)
        with self.assertRaises(Invalid):
            TrainingState("run", enabled, Cursor(), 0, 0.0, parameters, zeros, parameters[:-1])

    def test_optimizer_advances_ema_only_after_effective_updates(self):
        dataset = open_dataset(DEMO)
        plan = ema_settings().plan(dataset)
        state = TrainingState.initial("run", plan)
        decay = plan.ema.decay
        gradient = (2.0,) * len(state.parameters)
        applied = Optimizer.apply(state, Cursor(0, 4), 1.5, gradient)
        wanted = tuple(decay * a + (1.0 - decay) * b for a, b in zip(state.ema, applied.parameters, strict=True))
        self.assertEqual(applied.ema, wanted)
        skipped = Optimizer.apply(applied, Cursor(0, 6), 0, (0.0,) * len(gradient))
        self.assertEqual(skipped.ema, applied.ema)
        self.assertEqual(skipped.parameters, applied.parameters)
        self.assertEqual(TrainingState.from_v1(skipped.to_v1()), skipped)

    def test_ema_never_changes_regular_optimizer_trajectory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plain = Trainer(root / "plain", DEMO, settings()).run(run_id="plain")
            ema = Trainer(root / "ema", DEMO, ema_settings()).run(run_id="ema")
            self.assertEqual((plain.committed_step, plain.cursor_epoch, plain.cursor_ordinal),
                             (ema.committed_step, ema.cursor_epoch, ema.cursor_ordinal))
            plain_store, ema_store = SnapshotStore(root / "plain"), SnapshotStore(root / "ema")
            for left, right in zip(plain_store.list(), ema_store.list(), strict=True):
                self.assertEqual(left.state.parameters, right.state.parameters)
                self.assertEqual(left.state.velocity, right.state.velocity)
                self.assertEqual(left.state.step, right.state.step)
                self.assertIsNone(left.state.ema)
                self.assertIsNotNone(right.state.ema)
                self.assertEqual(right.state.plan.ema, EmaSpec(0.75))


class EmaTrainingTests(unittest.TestCase):
    def test_committed_ema_matches_independent_trajectory_for_both_models(self):
        for kind in ("linear", "tanh-mlp"):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                root = Path(directory)
                config = ema_settings(kind=kind)
                result = Trainer(root, DEMO, config).run(run_id=f"ema-{kind}")
                self.assertTrue(result.finished)
                store = SnapshotStore(root)
                self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
                chain = list(store.list())
                trajectory = expected_ema(chain, 0.75)
                for snapshot in chain:
                    self.assertEqual(snapshot.state.ema, trajectory[snapshot.ref.generation])

    def test_zero_weight_windows_and_aborted_attempts_leave_ema_untouched(self):
        killed = []

        def hook(event):
            if event.boundary == Boundary.CONTRIBUTION and event.details["kind"] == "bucket" and not killed:
                killed.append(event.rank)
                event.terminate(event.rank)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            write_fixture(data, all_zero=True)
            report = Trainer(root / "work", data, ema_settings(), hook=hook).run()
            self.assertEqual(report.committed_step, 0)
            self.assertEqual(report.reformations, 1)
            self.assertEqual(len(killed), 1)
            store = SnapshotStore(root / "work")
            chain = list(store.list())
            genesis_ema = chain[-1].state.ema
            self.assertTrue(all(snapshot.state.ema == genesis_ema for snapshot in chain))
            self.assertIsNone(ReferenceRunner(open_dataset(data)).compare(store))

    def test_inspect_returns_two_same_layout_tensor_views(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, ema_settings(kind="tanh-mlp")).run(run_id="ema-view")
            store = SnapshotStore(root)
            head = store.open()
            payload = ReceiptReader(store).describe(head, tensors=True)
            layout = head.state.plan.model.layout
            for key in ("parameters", "ema"):
                self.assertEqual([tensor["name"] for tensor in payload[key]], [s.name for s in layout.segments])
                self.assertEqual(
                    [len(tensor["values"]) for tensor in payload[key]], [s.size for s in layout.segments],
                )
            self.assertEqual(
                [tensor["name"] for tensor in payload["ema"]], [tensor["name"] for tensor in payload["parameters"]],
            )
            without_tensors = ReceiptReader(store).describe(head)
            self.assertNotIn("ema", without_tensors)
            # A selected generation view also carries the same-layout EMA tensors.
            selected = ReceiptReader(store).at(generation=1)
            selected_view = ReceiptReader(store).describe(selected, tensors=True)
            self.assertEqual(
                [tensor["name"] for tensor in selected_view["ema"]],
                [tensor["name"] for tensor in selected_view["parameters"]],
            )

    def test_snapshot_export_import_continues_identical_ema_trajectory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work, archive, restored = root / "work", root / "archive", root / "restored"
            config = ema_settings()
            Trainer(work, DEMO, config).run(run_id="ema-transfer", max_windows=3)
            index = export_checkpoint(SnapshotStore(work), archive, generation=2)
            import_checkpoint(archive, SnapshotStore(restored),
                              required_dataset=open_dataset(DEMO).identity.fingerprint)
            before = SnapshotStore(restored).open()
            self.assertIsNotNone(before.state.ema)
            self.assertEqual(before.ref, index.head)
            # Continue both lineages for the same number of additional windows.
            Trainer(restored, DEMO, config).resume_verified(max_windows=2)
            Trainer(work, DEMO, config).run(max_windows=2)
            work_by_generation = {snapshot.ref.generation: snapshot for snapshot in SnapshotStore(work).list()}
            restored_chain = list(SnapshotStore(restored).list())
            for copy in restored_chain:
                original = work_by_generation[copy.ref.generation]
                # Receipts carry per-run attempt and group-epoch identities, so only
                # the durable optimizer/EMA state must reproduce exactly.
                self.assertEqual(original.state, copy.state)
                self.assertEqual(original.state.ema, copy.state.ema)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(SnapshotStore(restored)))

    def test_tampered_ema_breaks_the_snapshot_chain_invariant(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, ema_settings()).run(run_id="ema-tamper", max_windows=2)
            store = SnapshotStore(root)
            head = store.head()
            state_path = root / "snapshots" / head.digest / "state.v1.json"
            document = json.loads(state_path.read_text())
            self.assertIsNotNone(document["ema"])
            document["ema"][0]["values"][0] += 1.0
            state_path.write_text(
                json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8",
            )
            with self.assertRaises(Corrupt):
                store.open(head)

    def test_resume_with_different_ema_policy_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Trainer(root, DEMO, ema_settings()).run(run_id="ema-policy", max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, settings()).resume_verified(max_windows=1)
            with self.assertRaises(Conflict):
                Trainer(root, DEMO, settings()).run(max_windows=1)


class EmaConfigTests(unittest.TestCase):
    def test_toml_table_enables_and_disables_the_ema_view(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            enabled = root / "enabled.toml"
            enabled.write_text("[ema]\ndecay = 0.99\n", encoding="utf-8")
            config = Config.load(enabled)
            self.assertEqual(config.ema, EmaSpec(0.99))
            explicit_off = root / "off.toml"
            explicit_off.write_text("[ema]\nenabled = false\n", encoding="utf-8")
            self.assertIsNone(Config.load(explicit_off).ema)
            table_only = root / "table.toml"
            table_only.write_text("[ema]\n", encoding="utf-8")
            self.assertEqual(Config.load(table_only).ema, EmaSpec())
            bad = root / "bad.toml"
            bad.write_text("[ema]\ndecay = 1.0\n", encoding="utf-8")
            with self.assertRaises(Invalid):
                Config.load(bad)
            bad_flag = root / "flag.toml"
            bad_flag.write_text('ema = {enabled = "yes"}\n', encoding="utf-8")
            with self.assertRaises(Invalid):
                Config.load(bad_flag)


if __name__ == "__main__":
    unittest.main()
