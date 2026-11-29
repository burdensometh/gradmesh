from pathlib import Path
from socket import socketpair
from tempfile import TemporaryDirectory
import unittest

from gradmesh.collective.protocol import Address, Member, Round
from gradmesh.collective.reduce import Reducer, StepCollective
from gradmesh.collective.wire import Frame, FrameCodec
from gradmesh.data import Cursor, ShardLedger, WindowPlanner, open_dataset
from gradmesh.errors import ProtocolError
from gradmesh.trainer.model import ModelSpec

from support import ROOT, write_fixture


class WireAndCollectiveTests(unittest.TestCase):
    def test_native_wire_roundtrip_and_stored_golden_frame(self):
        left, right = map(FrameCodec, socketpair())
        try:
            payload = Frame("ping", {"member": {"group": 1, "rank": 0, "incarnation": 1}, "nonce": "weighted-fixture"})
            left.send(payload)
            self.assertEqual(right.receive(), payload)
            self.assertEqual(left.stats.sent_bytes, right.stats.received_bytes)
            self.assertEqual(payload.encode(), (ROOT / "fixtures/frames/ping.v1.frame").read_bytes())
            left.channel.sendall(b"\0\0\0\0")
            with self.assertRaisesRegex(ProtocolError, "length"):
                right.receive()
        finally:
            left.close()
            right.close()

    def test_out_of_order_duplicate_and_old_member_do_not_close_early(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            write_fixture(root)
            dataset = open_dataset(root)
            window = WindowPlanner(dataset, seed=7, epochs=1, window=2, microbatch=2).plan(Cursor())
            shards = ShardLedger().assign(window.tickets, 3, dataset)
            layout = ModelSpec("linear", 2).layout
            members = tuple(Member(2, rank, 65 + rank) for rank in range(3))
            round_key = Round("run", 2, "attempt", 1, 0, "1" * 64)
            reducer = Reducer(layout, 2, shards)
            collective = StepCollective(round_key, members, reducer)
            old = Member(1, 0, 1)
            old_round = Round("run", 1, "old", 1, 0, "1" * 64)
            stale = Frame("bucket", {"address": Address(old_round, old).to_json(), "index": 0, "vector": [91, 92]})
            self.assertFalse(collective.ingest(members[0], stale))
            for member, shard in zip(reversed(members), reversed(shards), strict=True):
                address = Address(round_key, member).to_json()
                values = [3.0, 4.0] if shard.weight else [0.0, 0.0]
                seal = Frame("seal", {
                    "address": address, "tickets": shard.digest, "count": len(shard.tickets),
                    "active": shard.active_samples, "weight": shard.weight, "loss": 0.0, "compute_ns": 0,
                })
                self.assertTrue(collective.ingest(member, seal))
                self.assertFalse(collective.ingest(member, seal))
                collective.ingest(member, Frame("bucket", {"address": address, "index": 1, "vector": [0.0]}))
                self.assertFalse(reducer.complete)
                bucket = Frame("bucket", {"address": address, "index": 0, "vector": values})
                collective.ingest(member, bucket)
            self.assertTrue(reducer.complete)
            self.assertEqual(collective.stale, 1)
            self.assertEqual(collective.duplicates, 3)
            active_ranks = sum(shard.weight > 0 for shard in shards)
            self.assertEqual(reducer.finish().numerator, (3 * active_ranks, 4 * active_ranks, 0.0))
            address = Address(round_key, members[0]).to_json()
            changed = Frame("bucket", {"address": address, "index": 0, "vector": [11, 12]})
            with self.assertRaisesRegex(ProtocolError, "changed"):
                collective.ingest(members[0], changed)
