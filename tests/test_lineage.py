"""Append-only dataset lineage: registration guards, epoch activation and audits."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.coverage import CoverageAudit
from gradmesh.audit.explain import GradientExplainer
from gradmesh.audit.journal import EventJournal
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore
from gradmesh.checkpoint.transfer import check_export, export_checkpoint, import_checkpoint
from gradmesh.data import (
    Cursor, LineageStore, Sample, WindowPlanner, open_dataset, write_dataset,
)
from gradmesh.errors import Conflict
from gradmesh.group.faults import Boundary
from gradmesh.trainer.engine import Trainer

from support import settings


def rows_base():
    return tuple(
        Sample(f"s{index}", ((0, float(index - 2)), (1, (index % 3) * 0.25)), index / 5,
               (index % 3) * 0.5)
        for index in range(7)
    )


def rows_extended(base_path: Path, *, extra: int = 4) -> tuple[Sample, ...]:
    base = open_dataset(base_path)
    added = tuple(
        Sample(f"n{index}", ((0, 0.4 * index), (1, 0.5)), index / 7, 0.75)
        for index in range(extra)
    )
    return tuple(base.records.values()) + added


def write_sets(root: Path) -> tuple[Path, Path, Path, Path]:
    base = root / "base"
    write_dataset(base, label="base", width=2, samples=rows_base())
    extended = root / "extended"
    write_dataset(extended, label="base", width=2, samples=rows_extended(base))
    replaced = root / "replaced"
    changed = list(rows_base())
    first = changed[0]
    changed[0] = Sample(first.sample_id, first.features, first.target + 1.0, first.weight)
    write_dataset(replaced, label="base", width=2, samples=tuple(changed))
    deleted = root / "deleted"
    write_dataset(deleted, label="base", width=2, samples=rows_base()[:-1])
    return base, extended, replaced, deleted


class LineageRegistrationTests(unittest.TestCase):
    def test_append_only_guards_reject_replace_delete_and_past_epoch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, replaced, deleted = write_sets(root)
            work = root / "work"
            trainer = Trainer(work, base, settings(workers=2, epochs=3))
            trainer.run(max_windows=1)

            with self.assertRaisesRegex(Conflict, "replacing existing samples"):
                trainer.register_samples(replaced, effective_epoch=2)
            with self.assertRaisesRegex(Conflict, "deleting samples"):
                trainer.register_samples(deleted, effective_epoch=2)
            with self.assertRaisesRegex(Conflict, "future epoch"):
                trainer.register_samples(extended, effective_epoch=0)

            lineage = trainer.register_samples(extended, effective_epoch=1)
            self.assertEqual([v.sequence for v in lineage.revisions], [0, 1])
            self.assertEqual([v.effective_epoch for v in lineage.revisions], [0, 1])
            self.assertEqual(lineage.revisions[1].parent_fingerprint, lineage.revisions[0].fingerprint)

            # Registering the identical revision twice is rejected.
            with self.assertRaises(Conflict):
                trainer.register_samples(extended, effective_epoch=2)
            # Two revisions cannot share an activation epoch.
            again = root / "again"
            write_dataset(again, label="base", width=2,
                          samples=rows_extended(base) + (Sample("m0", ((0, 0.1),), 0.2, 0.5),))
            with self.assertRaisesRegex(Conflict, "already registered for epoch 1"):
                trainer.register_samples(again, effective_epoch=1)

            # The register on disk survived and is independently readable.
            reread = LineageStore(work).read()
            self.assertEqual(reread, lineage)

    def test_registration_requires_a_started_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            with self.assertRaisesRegex(Conflict, "start the training run"):
                Trainer(root / "work", base, settings()).register_samples(extended, effective_epoch=1)

    def test_width_change_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _, _, _ = write_sets(root)
            wide = root / "wide"
            write_dataset(wide, label="base", width=3,
                          samples=rows_base() + (Sample("n0", ((2, 0.7),), 0.1, 0.5),))
            work = root / "work"
            trainer = Trainer(work, base, settings())
            trainer.run(max_windows=1)
            with self.assertRaisesRegex(Conflict, "feature width"):
                trainer.register_samples(wide, effective_epoch=1)


class LineageTrainingTests(unittest.TestCase):
    def test_mid_epoch_registration_keeps_current_epoch_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=2)
            Trainer(work, base, cfg).run(max_windows=1)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)
            report = Trainer(work, base, cfg).run()
            self.assertTrue(report.finished)

            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())
            self.assertIsNone(ReferenceRunner(history).compare(store))

            base_fp = open_dataset(base).identity.fingerprint
            ext_fp = open_dataset(extended).identity.fingerprint
            stamped: list[tuple[int, object]] = []
            for view in ReceiptReader(store).follow(limit=100):
                receipt = view.to_json()
                stamped.append((receipt["cursor_start"]["epoch"], receipt.get("dataset")))
            # The first epoch-0 window predates registration (legacy, unstamped);
            # the remaining epoch-0 window still uses the base revision, while the
            # next epoch switches entirely to the new revision.
            epoch0 = [dataset for epoch, dataset in stamped if epoch == 0]
            epoch1 = {dataset for epoch, dataset in stamped if epoch == 1}
            self.assertEqual(epoch0[0], None)
            self.assertTrue(all(dataset == base_fp for dataset in epoch0[1:]))
            self.assertEqual(epoch1, {ext_fp})

            # Exactly one receipt-less boundary snapshot, between the epochs.
            boundaries = [s for s in store.list() if s.receipt is None and s.ref.generation != 0]
            self.assertEqual(len(boundaries), 1)
            boundary = boundaries[0]
            self.assertEqual(boundary.state.cursor, Cursor(1, 0))
            self.assertEqual(boundary.state.plan.dataset, ext_fp)

    def test_new_revision_is_used_from_the_next_epoch_with_more_samples(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=3)
            Trainer(work, base, cfg).run(max_windows=2)  # complete epoch 0
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)
            report = Trainer(work, base, cfg).run()
            self.assertTrue(report.finished)
            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())
            coverage = CoverageAudit(history, store).check()
            self.assertTrue(coverage["verified"])
            self.assertEqual([epoch["tickets"] for epoch in coverage["epochs"]], [7, 11, 11])

    def test_reopen_before_and_after_activation_resumes_from_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=2)
            first = Trainer(work, base, cfg).run(max_windows=1)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)

            # Reopen with zero windows: the committed head must remain untouched.
            idle = Trainer(work, base, cfg).run(max_windows=0)
            self.assertEqual(idle.commit_generation, first.commit_generation)

            # A verified resume recomputes the whole chain across the boundary.
            resumed = Trainer(work, base, cfg).resume_verified()
            self.assertTrue(resumed.finished)
            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())
            self.assertIsNone(ReferenceRunner(history).compare(store))

    def test_two_sequential_revisions_activate_on_different_epochs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _, _, _ = write_sets(root)
            first_ext = root / "r1"
            write_dataset(first_ext, label="base", width=2,
                          samples=rows_extended(base, extra=2))
            second_ext = root / "r2"
            write_dataset(second_ext, label="base", width=2,
                          samples=rows_extended(base, extra=5))
            work = root / "work"
            cfg = settings(workers=2, epochs=3)
            Trainer(work, base, cfg).run(max_windows=2)
            Trainer(work, base, cfg).register_samples(first_ext, effective_epoch=1)
            Trainer(work, base, cfg).register_samples(second_ext, effective_epoch=2)
            report = Trainer(work, base, cfg).run()
            self.assertTrue(report.finished)
            store = SnapshotStore(work)
            registry = LineageStore(work)
            lineage = registry.read()
            self.assertEqual(len(lineage.revisions), 3)
            history = registry.open_history(lineage)
            self.assertIsNone(ReferenceRunner(history).compare(store))
            coverage = CoverageAudit(history, store).check()
            self.assertEqual([epoch["tickets"] for epoch in coverage["epochs"]], [7, 9, 12])
            fingerprints = [v.fingerprint for v in lineage.revisions]
            self.assertEqual(
                [history.at_epoch(epoch).identity.fingerprint for epoch in range(3)], fingerprints,
            )

    def test_planner_tickets_carry_the_active_revision_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            base_data = open_dataset(base)
            ext_data = open_dataset(extended)
            lineage = LineageStore(root / "lineage-work")
            lineage.initialize("run-plan", base_data)
            registered = lineage.append("run-plan", ext_data, effective_epoch=1)
            history = lineage.open_history(registered)
            self.assertEqual(history.base.identity.fingerprint, base_data.identity.fingerprint)
            planner = WindowPlanner(history, seed=7, epochs=2, window=4, microbatch=2)

            def all_tickets(epoch: int):
                cursor = Cursor(epoch, 0)
                tickets = []
                while (window := planner.plan(cursor)) is not None and window.start.epoch == epoch:
                    tickets.extend(window.tickets)
                    cursor = window.end
                return tuple(tickets)

            epoch0, epoch1 = all_tickets(0), all_tickets(1)
            self.assertEqual({t.dataset for t in epoch0}, {base_data.identity.fingerprint})
            self.assertEqual({t.dataset for t in epoch1}, {ext_data.identity.fingerprint})
            self.assertIn("n0", [t.sample_id for t in epoch1])
            self.assertNotIn("n0", [t.sample_id for t in epoch0])
            self.assertEqual(len(epoch0), 7)
            self.assertEqual(len(epoch1), 11)


    def test_worker_fault_after_activation_replays_from_the_authoritative_head(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=3, epochs=2)
            Trainer(work, base, cfg).run(max_windows=2)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)

            killed = []

            def hook(event):
                if (
                    event.boundary == Boundary.CONTRIBUTION
                    and (event.details or {}).get("kind") == "bucket"
                    and not killed
                ):
                    killed.append(event.rank)
                    event.terminate(event.rank)

            report = Trainer(work, base, cfg, hook=hook).run()
            self.assertTrue(report.finished)
            self.assertEqual(report.reformations, 1)
            self.assertEqual(report.final_workers, 2)
            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())
            self.assertIsNone(ReferenceRunner(history).compare(store))

    def test_reuse_workers_still_replaces_the_group_at_a_revision_switch(self):
        from dataclasses import replace

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            base_cfg = settings(workers=3, epochs=2)
            cfg = replace(base_cfg, execution=replace(base_cfg.execution, reuse_workers=True))
            Trainer(work, base, cfg).run(max_windows=2)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)
            report = Trainer(work, base, cfg).run()
            self.assertTrue(report.finished)
            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())
            self.assertIsNone(ReferenceRunner(history).compare(store))

            groups = [
                event.detail["members"]
                for event in EventJournal.read(work) if event.kind == "group_ready"
            ]
            # The post-activation group starts at full width; every process is new
            # because none could carry the previous revision bundle in memory.
            activated = groups[-1]
            self.assertEqual(len(activated), 3)
            earlier_pids = {member["pid"] for group in groups[:-1] for member in group}
            self.assertTrue(all(member["pid"] not in earlier_pids for member in activated))


class LineageLegacyTests(unittest.TestCase):
    def test_legacy_workspace_reconstructs_its_base_lineage_on_resume(self):
        from gradmesh.checkpoint import SnapshotStore as Store

        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=2)
            Trainer(work, base, cfg).run(max_windows=2)
            # Simulate a pre-lineage workspace by removing the register.
            lineage_path = work / "lineage.v1.json"
            self.assertTrue(lineage_path.exists())
            lineage_path.unlink()
            self.assertIsNone(LineageStore(work).read())

            report = Trainer(work, base, cfg).resume_verified()
            lineage = LineageStore(work).read()
            self.assertIsNotNone(lineage)
            self.assertEqual(len(lineage.revisions), 1)
            self.assertEqual(lineage.base_fingerprint, open_dataset(base).identity.fingerprint)
            self.assertIsNone(
                ReferenceRunner(LineageStore(work).open_history(lineage)).compare(Store(work))
            )
            self.assertTrue(report.finished or report.commit_generation >= 3)


class LineageAuditTests(unittest.TestCase):
    def test_reference_coverage_and_explainer_recompute_historic_revisions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=2, kind="linear")
            Trainer(work, base, cfg).run(max_windows=2)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)
            Trainer(work, base, cfg).run()
            store = SnapshotStore(work)
            registry = LineageStore(work)
            history = registry.open_history(registry.read())

            self.assertIsNone(ReferenceRunner(history).compare(store))
            coverage = CoverageAudit(history, store).check()
            self.assertTrue(coverage["verified"])

            # Explain a post-activation receipt using the revision's own samples.
            post = next(
                row for row in store.list()
                if row.receipt is not None and row.receipt.start.epoch == 1
            )
            explanation = GradientExplainer(history, store).explain(
                generation=post.ref.generation, tensor="weight", address=(0,),
            ).to_json(limit=64)
            self.assertEqual(explanation["sample_count"], post.receipt.count)
            self.assertTrue(
                all(term["sample"].startswith(("s", "n")) for term in explanation["terms"])
            )

    def test_checkpoint_export_carries_the_lineage_and_resumes_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, extended, _, _ = write_sets(root)
            work = root / "work"
            cfg = settings(workers=2, epochs=2)
            Trainer(work, base, cfg).run(max_windows=2)
            Trainer(work, base, cfg).register_samples(extended, effective_epoch=1)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive)
            self.assertEqual(index.revision_count, 2)
            self.assertEqual(check_export(archive).revision_count, 2)

            restored = SnapshotStore(root / "restored")
            import_checkpoint(archive, restored, required_dataset=open_dataset(base).identity.fingerprint)
            copied = LineageStore(restored.root).read()
            self.assertEqual(copied, LineageStore(work).read())
            report = Trainer(restored.root, base, cfg).resume_verified()
            self.assertTrue(report.finished)
            registry = LineageStore(restored.root)
            self.assertIsNone(
                ReferenceRunner(registry.open_history(registry.read())).compare(restored)
            )


if __name__ == "__main__":
    unittest.main()
