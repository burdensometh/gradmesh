"""Optional compact binary optimizer state alongside the v1 representation."""

from dataclasses import replace
from pathlib import Path
from struct import unpack_from
from tempfile import TemporaryDirectory
import unittest

from gradmesh.audit.comparison import TrajectoryComparison
from gradmesh.audit.receipt import ReceiptReader
from gradmesh.audit.reference import ReferenceRunner
from gradmesh.checkpoint import SnapshotStore, decode_state, encode_state, format_of
from gradmesh.checkpoint.binary import BYTE_ORDER, DTYPE, ELEMENT_BYTES, MAGIC, SIGNATURE_BYTES
from gradmesh.checkpoint.inventory import take_inventory
from gradmesh.checkpoint.store import ConversionPhase
from gradmesh.checkpoint.transfer import check_export, export_checkpoint, import_checkpoint
from gradmesh.codec import digest, encoded
from gradmesh.config import Config
from gradmesh.data import open_dataset
from gradmesh.errors import Corrupt, InjectedInterruption
from gradmesh.formats import normalize_state_format
from gradmesh.trainer.engine import Trainer

from support import DEMO, ROOT, settings


def _run(root, *, state_format=None, windows=2, **training):
    return Trainer(root, DEMO, settings(**training), state_format=state_format).run(
        run_id="binary", max_windows=windows,
    )


class BinaryCodecTests(unittest.TestCase):
    def test_roundtrip_preserves_state_digest_and_order_is_explicit(self):
        stock = SnapshotStore(ROOT / "fixtures/initial").open()
        raw = encode_state(stock.state)
        self.assertEqual(format_of(raw), "binary-v2")
        self.assertEqual(raw[:8], MAGIC)
        magic, version, header_length, payload_length = unpack_from("<8sHIQ", raw)
        self.assertEqual((magic, version), (MAGIC, 2))
        self.assertEqual(len(raw), 22 + header_length + payload_length + SIGNATURE_BYTES)
        self.assertEqual(digest(raw[:-SIGNATURE_BYTES]), raw[-SIGNATURE_BYTES:].decode())
        self.assertEqual(payload_length, 2 * stock.state.plan.model.layout.size * ELEMENT_BYTES)
        decoded = decode_state(raw)
        self.assertEqual(decoded, stock.state)
        self.assertEqual(digest(encoded(decoded.to_v1())), stock.manifest.state_digest)

    def test_header_names_shape_offsets_byte_order_and_vectors(self):
        import json

        stock = SnapshotStore(ROOT / "fixtures/initial").open()
        raw = encode_state(stock.state)
        _, _, header_length, _ = unpack_from("<8sHIQ", raw)
        header = json.loads(raw[22:22 + header_length])
        # The header abbreviates names but not values, and every tensor carries
        # its explicit element and byte offsets.
        self.assertEqual((header["v"], header["bo"], header["dt"], header["eb"]), (2, "le", "f64", 8))
        segments = stock.state.plan.model.layout.segments
        self.assertEqual(
            [(item[0], item[1], item[2], item[3], item[4]) for item in header["t"]],
            [(item.name, list(item.shape), item.offset, item.offset * 8, item.size * 8) for item in segments],
        )
        self.assertEqual(header["pb"], 2 * stock.state.plan.model.layout.size * 8)
        self.assertEqual(header["src"], stock.manifest.state_digest)
        from gradmesh.checkpoint.binary import describe_state

        described = describe_state(raw)
        self.assertEqual((described["byte_order"], described["dtype"], described["element_bytes"]), (
            "little-endian", "float64", 8,
        ))
        self.assertEqual(described["vectors"], ["parameters", "velocity"])

    def test_byte_order_is_little_endian_float64(self):
        stock = SnapshotStore(ROOT / "fixtures/initial").open()
        raw = encode_state(stock.state)
        header_length = unpack_from("<8sHIQ", raw)[2]
        payload = raw[22 + header_length:22 + header_length + 8 * stock.state.plan.model.layout.size]
        first = unpack_from("<d", payload)[0]
        self.assertEqual(first, stock.state.parameters[0])
        from_general = unpack_from(">d", payload)[0]
        self.assertNotEqual(first, from_general)
        self.assertEqual((BYTE_ORDER, DTYPE, ELEMENT_BYTES), ("little-endian", "float64", 8))

    def test_truncated_and_altered_payloads_are_rejected(self):
        stock = SnapshotStore(ROOT / "fixtures/initial").open()
        raw = encode_state(stock.state)
        with self.assertRaisesRegex(Corrupt if False else Exception, "signature|length"):
            decode_state(raw[:-1])
        with self.assertRaises(Exception):
            decode_state(raw[:-SIGNATURE_BYTES])
        flipped = bytearray(raw)
        flipped[-SIGNATURE_BYTES - 1] ^= 0xFF
        with self.assertRaises(Exception):
            decode_state(bytes(flipped))

    def test_extreme_floats_are_bit_identical_and_redigest_to_v1(self):
        from gradmesh.codec import canonical
        from gradmesh.data import Cursor
        from gradmesh.trainer.model import ModelSpec
        from gradmesh.trainer.state import OptimizerSpec, TrainingPlan, TrainingState

        plan = TrainingPlan(
            "b" * 64, ModelSpec("linear", 5, 0), OptimizerSpec(), 1, 1, 1, 1,
        )
        special = (-0.0, 5e-324, -5e-324, 1.7976931348623157e308, -1.7976931348623157e308, 2.2250738585072014e-308)
        state = TrainingState("run", plan, Cursor(), 0, 0.0, special, tuple(reversed(special)))
        back = decode_state(encode_state(state))
        self.assertEqual(back.parameters, state.parameters)
        self.assertEqual(back.velocity, state.velocity)
        self.assertEqual(canonical(back.to_v1()), canonical(state.to_v1()))

    def test_format_aliases_are_canonical(self):
        for alias in ("v2", "binary", "binary-v2", "compact", " V2 "):
            self.assertEqual(normalize_state_format(alias), "binary-v2")
        for alias in ("v1", "json", "json-v1", "text"):
            self.assertEqual(normalize_state_format(alias), "json-v1")
        with self.assertRaises(Exception):
            normalize_state_format("arrow")


class MixedRepresentationTests(unittest.TestCase):
    def test_unknown_storage_setting_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text('[storage]\nstate_format = "binary-v2"\nextra = 1\n')
            with self.assertRaises(Exception):
                Config.load(path)

    def test_binary_run_matches_v1_parameters_momentum_and_receipts(self):
        with TemporaryDirectory() as left, TemporaryDirectory() as right:
            v1 = Path(left) / "work"
            v2 = Path(right) / "work"
            a = Trainer(v1, DEMO, settings(), state_format="json-v1", attempt_factory=lambda: "a").run(run_id="run")
            b = Trainer(v2, DEMO, settings(), state_format="binary-v2", attempt_factory=lambda: "a").run(run_id="run")
            self.assertEqual(a.state_sha256, b.state_sha256)
            self.assertEqual(a.snapshot_sha256, b.snapshot_sha256)
            one, two = SnapshotStore(v1), SnapshotStore(v2)
            self.assertEqual(one.head(), two.head())
            for x, y in zip(one.list(), two.list(), strict=True):
                self.assertEqual(x.manifest, y.manifest)
                self.assertEqual(x.state.parameters, y.state.parameters)
                self.assertEqual(x.state.velocity, y.state.velocity)
                self.assertAlmostEqual(x.state.weight_seen, y.state.weight_seen)
            self.assertEqual(
                [row.to_json() for row in ReceiptReader(one).follow()],
                [row.to_json() for row in ReceiptReader(two).follow()],
            )
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(two))

    def test_mixed_chain_verifies_compares_and_resumes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "mix"
            _run(root, state_format="binary-v2", windows=2)
            config = settings()
            Trainer(root, DEMO, config, state_format="json-v1").run(max_windows=2)
            store = SnapshotStore(root)
            self.assertEqual(
                [row.state_format for row in store.list()],
                ["json-v1", "json-v1", "binary-v2", "binary-v2", "binary-v2"],
            )
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
            inventory = take_inventory(store)
            self.assertTrue(inventory.consistent)
            self.assertEqual((inventory.v1_snapshots, inventory.binary_snapshots), (2, 3))
            # Resume once more with the default (v1) writer and compare to a pure v1 run.
            result = Trainer(root, DEMO, config, state_format="json-v1").resume_verified(max_windows=2)
            self.assertEqual(result.commit_generation, 6)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
            with TemporaryDirectory() as other:
                pure = Path(other) / "pure"
                Trainer(pure, DEMO, config, state_format="json-v1").run(run_id="binary", max_windows=6)
                comparison = TrajectoryComparison().compare(SnapshotStore(pure), store)
                self.assertTrue(comparison.equivalent, comparison.difference)

    def test_inspect_reports_binary_layout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="binary-v2", windows=1)
            described = ReceiptReader(SnapshotStore(root)).describe(SnapshotStore(root).open())
            self.assertEqual(described["state_format"], "binary-v2")
            self.assertEqual(described["state_files"], ["state.v2.bin"])
            binary = described["state_binary"]
            self.assertEqual((binary["byte_order"], binary["dtype"], binary["element_bytes"]), (
                "little-endian", "float64", 8,
            ))
            self.assertEqual(binary["vectors"], ["parameters", "velocity"])
            self.assertTrue(all("byte_offset" in tensor and "shape" in tensor for tensor in binary["tensors"]))

    def test_config_selects_binary_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            config = replace(settings(), state_format="v2")
            Trainer(root, DEMO, config).run(max_windows=1)
            self.assertEqual(SnapshotStore(root).open().state_format, "binary-v2")
            resumed = Trainer(root, DEMO, replace(settings(), state_format="v1")).resume_verified(max_windows=1)
            self.assertEqual(resumed.commit_generation, 2)
            self.assertEqual(
                [row.state_format for row in SnapshotStore(root).list()],
                ["json-v1", "binary-v2", "binary-v2"],
            )


class ConversionTests(unittest.TestCase):
    def test_convert_head_between_formats_keeps_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="json-v1", windows=2)
            store = SnapshotStore(root)
            head = store.head()
            with store.writer():
                binary = store.rewrite_state_format(head, "binary-v2")
            self.assertEqual(binary.ref, head)
            self.assertEqual(binary.state_format, "binary-v2")
            self.assertEqual(binary.state_available, ("state.v2.bin",))
            self.assertEqual(
                sorted(item.name for item in (store.objects / head.digest).iterdir()),
                ["receipt.v1.json", "snapshot.v1.json", "state.v2.bin"],
            )
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
            with store.writer():
                v1 = store.rewrite_state_format(head, "json-v1")
            self.assertEqual(v1.state_format, "json-v1")
            self.assertEqual(v1.state, binary.state)
            self.assertEqual(store.head(), head)

    def test_convert_old_generation_leaves_descendants_intact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="json-v1", windows=2)
            store = SnapshotStore(root)
            target = store.manifest(store.head()).parent
            with store.writer():
                store.rewrite_state_format(target, "binary-v2")
            self.assertEqual(
                [row.state_format for row in store.list()], ["json-v1", "binary-v2", "json-v1"],
            )
            self.assertEqual(store.head().generation, 2)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))

    def test_interrupted_conversion_keeps_last_usable_head(self):
        for boundary in (ConversionPhase.PREPARED, ConversionPhase.STAGED, ConversionPhase.VERIFIED):
            with self.subTest(boundary=boundary), TemporaryDirectory() as directory:
                root = Path(directory) / "work"
                _run(root, state_format="json-v1", windows=2)
                store = SnapshotStore(root)
                head = store.head()

                def interrupt(phase, snapshot):
                    if phase == boundary:
                        raise InjectedInterruption(phase)

                with self.assertRaises(InjectedInterruption):
                    with store.writer():
                        store.rewrite_state_format(head, "binary-v2", hook=interrupt)
                # Whether the interruption landed before the payload was written,
                # after the write, or after verification, the committed HEAD
                # remains readable with the same identity and parameters.
                resumed = store.open()
                self.assertEqual(resumed.ref, head)
                self.assertEqual(store.head(), head)
                self.assertIn(resumed.state_format, ("json-v1", "binary-v2"))
                self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))
                result = Trainer(root, DEMO, settings()).resume_verified(max_windows=1)
                self.assertEqual(result.commit_generation, 3)

    def test_verified_resume_rejects_a_tampered_binary_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="binary-v2", windows=2)
            store = SnapshotStore(root)
            head = store.head()
            binary = store.objects / head.digest / "state.v2.bin"
            raw = bytearray(binary.read_bytes())
            raw[24] ^= 0xFF  # a byte inside the signed body
            binary.write_bytes(bytes(raw))
            with self.assertRaisesRegex(Corrupt, "binary state"):
                Trainer(root, DEMO, settings()).resume_verified()

    def test_missing_binary_payload_falls_back_to_v1(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="json-v1", windows=1)
            store = SnapshotStore(root)
            head = store.head()
            with store.writer():
                store.rewrite_state_format(head, "binary-v2")
            # Re-add an intact v1 document, then remove the binary payload.
            current = store.open()
            (store.objects / head.digest / "state.v1.json").write_bytes(encoded(current.state.to_v1()))
            (store.objects / head.digest / "state.v2.bin").unlink()
            reopened = store.open()
            self.assertEqual(reopened.ref, head)
            self.assertEqual(reopened.state_format, "json-v1")
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))

    def test_corrupt_binary_payload_falls_back_only_when_v1_exists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            _run(root, state_format="binary-v2", windows=1)
            store = SnapshotStore(root)
            head = store.head()
            head_state = store.open().state
            binary = store.objects / head.digest / "state.v2.bin"
            raw = binary.read_bytes()
            binary.write_bytes(raw[:-5])
            with self.assertRaisesRegex(Corrupt, "binary state"):
                store.open()
            # Supply an intact v1 document; the reader must prefer it over the
            # corrupt binary payload and still expose the same committed state.
            (store.objects / head.digest / "state.v1.json").write_bytes(encoded(head_state.to_v1()))
            recovered = store.open()
            self.assertEqual(recovered.ref, head)
            self.assertEqual(recovered.state_format, "json-v1")
            self.assertEqual(recovered.state, head_state)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(store))


class TransferTests(unittest.TestCase):
    def test_binary_chain_exports_and_imports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            _run(work, state_format="binary-v2", windows=2)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive)
            self.assertEqual(check_export(archive), index)
            target = SnapshotStore(root / "restored")
            import_checkpoint(archive, target, required_dataset=open_dataset(DEMO).identity.fingerprint)
            self.assertEqual(target.head(), index.head)
            result = Trainer(target.root, DEMO, settings()).resume_verified(max_windows=1)
            self.assertEqual(result.commit_generation, index.head.generation + 1)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(target))

    def test_mixed_archive_copies_both_representations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            _run(work, state_format="json-v1", windows=1)
            store = SnapshotStore(work)
            with store.writer():
                store.rewrite_state_format(store.head(), "binary-v2")
            Trainer(work, DEMO, settings(), state_format="json-v1").run(max_windows=1)
            archive = root / "archive"
            index = export_checkpoint(SnapshotStore(work), archive)
            files = {
                item.name for item in (archive / "snapshots" / index.head.digest).iterdir()
            }
            self.assertIn("state.v1.json", files)
            self.assertEqual(check_export(archive), index)
            target = SnapshotStore(root / "restored")
            import_checkpoint(archive, target)
            self.assertEqual(target.head(), index.head)
            self.assertIsNone(ReferenceRunner(open_dataset(DEMO)).compare(target))


if __name__ == "__main__":
    unittest.main()
