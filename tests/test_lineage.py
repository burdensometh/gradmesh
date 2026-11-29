import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.receipt import ReceiptReader
from gradmesh.checkpoint import SnapshotStore
from gradmesh.checkpoint.lineage import (
    INDEX_NAME, LineageIndex, read_lineage_index, rebuild_lineage_index,
)
from gradmesh.errors import Invalid
from gradmesh.trainer.engine import Trainer

from support import DEMO, ROOT, settings, write_fixture


class LineageIndexTests(unittest.TestCase):
    def _train(self, root: Path, windows: int) -> SnapshotStore:
        Trainer(root, DEMO, settings()).run(max_windows=windows)
        return SnapshotStore(root)

    def test_index_tracks_every_committed_generation_and_head(self):
        with TemporaryDirectory() as directory:
            store = self._train(Path(directory), 6)
            index = read_lineage_index(store)
            self.assertIsNotNone(index)
            assert index is not None
            self.assertEqual(index.head, store.head())
            self.assertEqual([entry.generation for entry in index.entries], list(range(7)))
            self.assertTrue(all(entry.applied for entry in index.entries[1:]))
            # Parent links form the exact committed chain.
            for earlier, later in zip(index.entries, index.entries[1:]):
                self.assertEqual(later.parent, earlier.snapshot_digest)
            self.assertIsNone(index.entries[0].parent)
            self.assertEqual(index.entries[0].step, 0)

    def test_early_generation_reads_one_state_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 16)
            chain_length = SnapshotStore(root).head().generation

            walk_store = SnapshotStore(root)
            ReceiptReader(walk_store)._walk(1, None)
            walk_bytes = walk_store.read_metrics.bytes
            self.assertEqual(walk_store.read_metrics.state_reads, chain_length)
            self.assertGreaterEqual(chain_length, 4)

            indexed_store = SnapshotStore(root)
            found = ReceiptReader(indexed_store).at(generation=1)
            self.assertEqual(found.ref.generation, 1)
            self.assertEqual(indexed_store.read_metrics.state_reads, 1)
            # The whole point: at least a fourfold cut in snapshot state bytes
            # for an early-generation query on a fixed-length chain.
            self.assertLessEqual(indexed_store.read_metrics.bytes * 4, walk_bytes)

    def test_indexed_lookup_matches_chain_walk_for_generation_and_step(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 8)
            reader = ReceiptReader(SnapshotStore(root))
            for generation in range(9):
                via_index = reader.at(generation=generation)
                via_walk = ReceiptReader(SnapshotStore(root))._walk(generation, None)
                self.assertEqual(via_index.ref, via_walk.ref)
            head = reader.at()
            for step in range(head.state.step + 1):
                via_index = reader.at(step=step)
                via_walk = ReceiptReader(SnapshotStore(root))._walk(None, step)
                self.assertEqual(via_index.ref, via_walk.ref)
                self.assertEqual(via_index.state.step, step)

    def test_zero_weight_skips_keep_step_and_generation_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            write_fixture(data, all_zero=True)
            Trainer(root / "work", data, settings()).run()
            store = SnapshotStore(root / "work")
            index = read_lineage_index(store)
            assert index is not None
            self.assertTrue(all(not entry.applied for entry in index.entries[1:]))
            self.assertTrue(all(entry.step == 0 for entry in index.entries))
            # Step zero resolves to genesis, never to a skipped generation.
            self.assertEqual(ReceiptReader(store).at(step=0).ref.generation, 0)
            # Skipped generations remain directly addressable by generation.
            self.assertEqual(ReceiptReader(SnapshotStore(store.root)).at(generation=3).ref.generation, 3)
            with self.assertRaises(Invalid):
                ReceiptReader(SnapshotStore(store.root)).at(step=1)

    def test_missing_index_falls_back_to_chain_walk(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 5)
            (root / INDEX_NAME).unlink()
            self.assertIsNone(read_lineage_index(SnapshotStore(root)))
            reader = ReceiptReader(SnapshotStore(root))
            self.assertEqual(reader.at(generation=2).ref.generation, 2)
            self.assertEqual(reader.at(step=1).state.step, 1)
            # The fallback rebuild on the next publication restores the index.
            Trainer(root, DEMO, settings()).run(max_windows=1)
            self.assertIsNotNone(read_lineage_index(SnapshotStore(root)))

    def test_index_stays_consistent_across_separate_training_sessions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = Trainer(root, DEMO, settings()).run(max_windows=3)
            self.assertEqual(first.commit_generation, 3)
            mid = read_lineage_index(SnapshotStore(root))
            assert mid is not None
            self.assertEqual([e.generation for e in mid.entries], [0, 1, 2, 3])
            # A brand-new coordinator process/store resumes the same workspace.
            second = Trainer(root, DEMO, settings()).run(max_windows=2)
            self.assertEqual(second.commit_generation, 5)
            index = read_lineage_index(SnapshotStore(root))
            assert index is not None
            self.assertEqual(index.head, SnapshotStore(root).head())
            self.assertEqual([e.generation for e in index.entries], list(range(6)))
            # Every historical generation and step remains directly resolvable.
            reader = ReceiptReader(SnapshotStore(root))
            for generation in range(6):
                self.assertEqual(reader.at(generation=generation).ref.generation, generation)

    def test_out_of_range_target_is_rejected_without_a_chain_walk(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 4)
            store = SnapshotStore(root)
            with self.assertRaises(Invalid):
                ReceiptReader(store).at(generation=50)
            # The complete, HEAD-bound index proves invisibility without opening
            # any optimizer state file.
            self.assertEqual(store.read_metrics.state_reads, 0)
            with self.assertRaises(Invalid):
                ReceiptReader(SnapshotStore(root)).at(step=50)

    def test_corrupt_or_stale_index_is_ignored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 5)
            index_path = root / INDEX_NAME
            baseline = json.loads(index_path.read_text())

            def expect_fallback(payload):
                index_path.write_bytes(payload)
                store = SnapshotStore(root)
                self.assertIsNone(read_lineage_index(store))
                self.assertEqual(ReceiptReader(store).at(generation=3).ref.generation, 3)

            expect_fallback(b"{not json")
            document = json.loads(json.dumps(baseline))
            document["entries"][2]["sha256"] = "a" * 64
            expect_fallback(json.dumps(document).encode())
            document = json.loads(json.dumps(baseline))
            document["head"]["generation"] = 999
            expect_fallback(json.dumps(document).encode())
            document = json.loads(json.dumps(baseline))
            del document["entries"][3]
            expect_fallback(json.dumps(document).encode())

    def test_index_cannot_point_a_query_at_an_unpublished_object(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 4)
            # Forge an index naming a generation beyond HEAD with a digest that
            # has no object directory at all.
            head = SnapshotStore(root).head()
            forged = {
                "version": 1, "head": head.to_json(),
                "entries": [
                    *(entry.to_v1() for entry in read_lineage_index(SnapshotStore(root)).entries),
                    {
                        "generation": 5, "sha256": "f" * 64, "parent_sha256": head.digest,
                        "committed_step": 9, "applied": True,
                    },
                ],
            }
            (root / INDEX_NAME).write_text(json.dumps(forged))
            reader = ReceiptReader(SnapshotStore(root))
            # The forged tail makes the index invalid, so it is ignored and the
            # authoritative chain reports the request as not visible.
            with self.assertRaises(Invalid):
                reader.at(generation=5)
            self.assertEqual(reader.at(generation=2).ref.generation, 2)

    def test_rebuild_projects_chain_without_opening_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._train(root, 6)
            (root / INDEX_NAME).unlink()
            store = SnapshotStore(root)
            rebuilt = rebuild_lineage_index(store)
            self.assertIsNotNone(rebuilt)
            assert rebuilt is not None
            self.assertEqual(rebuilt.head, store.head())
            self.assertEqual(store.read_metrics.state_reads, 0)
            self.assertEqual(len(rebuilt.entries), 7)
            # A rebuilt projection is accepted by the same validation path.
            self.assertEqual(LineageIndex.from_v1(rebuilt.to_v1()), rebuilt)

    def test_stock_fixture_without_index_still_answers_queries(self):
        stock = SnapshotStore(ROOT / "fixtures/continued")
        self.assertIsNone(read_lineage_index(stock))
        reader = ReceiptReader(stock)
        self.assertEqual(reader.at(generation=3).ref.generation, 3)
        self.assertEqual(reader.at(step=4).state.step, 4)


if __name__ == "__main__":
    unittest.main()
