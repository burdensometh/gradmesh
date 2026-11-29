from pathlib import Path
from socket import socketpair
from tempfile import TemporaryDirectory
import threading
import unittest

from gradmesh.collective.inbox import FrameInbox
from gradmesh.collective.protocol import Address, Member, Round
from gradmesh.collective.reduce import Reducer, StepCollective
from gradmesh.collective.wire import (
    COALESCE_MAX_BUFFERED_BYTES,
    COALESCE_MAX_FRAMES,
    Frame,
    FrameCodec,
    WireStats,
)
from gradmesh.data import Cursor, ShardLedger, WindowPlanner, open_dataset
from gradmesh.errors import ProtocolError
from gradmesh.trainer.model import ModelSpec

from support import ROOT, write_fixture


def _drain(socket_, store, finished):
    chunks = bytearray()
    socket_.setblocking(False)
    while not finished.is_set():
        try:
            chunk = socket_.recv(65536)
        except BlockingIOError:
            finished.wait(0.005)
            continue
        except OSError:
            break
        if not chunk:
            break
        chunks.extend(chunk)
    # Final non-blocking sweep for bytes the peer already handed to the kernel.
    while True:
        try:
            chunk = socket_.recv(65536)
        except BlockingIOError:
            break
        except OSError:
            break
        if not chunk:
            break
        chunks.extend(chunk)
    store["data"] = bytes(chunks)


def _feed_frames(raw):
    # Mirror the production FrameInbox, which is fed one read buffer at a time.
    inbox = FrameInbox(WireStats())
    for offset in range(0, len(raw), 65536):
        inbox.feed(raw[offset:offset + 65536])
    frames = []
    while inbox.pending:
        frames.append(inbox.pop())
    return frames


class WriteCoalescingTests(unittest.TestCase):
    def _start_drain(self, socket_):
        store = {}
        finished = threading.Event()
        thread = threading.Thread(target=_drain, args=(socket_, store, finished))
        thread.start()
        return thread, finished, store, socket_

    def _close(self, left, right, thread, finished):
        finished.set()
        thread.join()
        left.close()
        right.close()

    def _decode(self, raw):
        return _feed_frames(raw)

    def test_buffered_frames_share_one_write_and_preserve_order(self):
        left, right = socketpair()
        thread, finished, store, peer = self._start_drain(right)
        codec = FrameCodec(left)
        try:
            for index in range(COALESCE_MAX_FRAMES):
                codec.buffer_send(Frame("bucket", {"index": index}))
            self.assertEqual(codec.buffered_frames, COALESCE_MAX_FRAMES)
            self.assertEqual(codec.stats.send_calls, 0)
            codec.flush()
            self.assertEqual(codec.buffered_frames, 0)
            self.assertEqual(codec.stats.send_calls, 1)
            self.assertEqual(codec.stats.sent_frames, COALESCE_MAX_FRAMES)
        finally:
            self._close(left, peer, thread, finished)
        frames = self._decode(store["data"])
        self.assertEqual([frame.body["index"] for frame in frames], list(range(COALESCE_MAX_FRAMES)))

    def test_direct_send_flushes_pending_frames_first(self):
        left, right = socketpair()
        thread, finished, store, peer = self._start_drain(right)
        codec = FrameCodec(left)
        try:
            codec.buffer_send(Frame("bucket", {"index": 7}))
            codec.send(Frame("seal", {"sealed": True}))
            self.assertEqual(codec.stats.send_calls, 2)
            self.assertEqual(codec.stats.sent_frames, 2)
        finally:
            self._close(left, peer, thread, finished)
        self.assertEqual([frame.kind for frame in self._decode(store["data"])], ["bucket", "seal"])

    def test_frame_count_bound_forces_a_new_write_window(self):
        left, right = socketpair()
        thread, finished, store, peer = self._start_drain(right)
        codec = FrameCodec(left)
        try:
            for _ in range(COALESCE_MAX_FRAMES + 1):
                codec.buffer_send(Frame("bucket", {}))
            self.assertEqual(codec.buffered_frames, 1)
            self.assertEqual(codec.stats.send_calls, 1)
            codec.flush()
            self.assertEqual(codec.stats.send_calls, 2)
        finally:
            self._close(left, peer, thread, finished)
        self.assertEqual(len(self._decode(store["data"])), COALESCE_MAX_FRAMES + 1)

    def test_byte_bound_keeps_a_large_frame_in_its_own_write(self):
        left, right = socketpair()
        thread, finished, store, peer = self._start_drain(right)
        codec = FrameCodec(left)
        try:
            codec.buffer_send(Frame("bucket", {"pad": "x" * 64}))
            oversized = Frame("bucket", {"pad": "y" * (COALESCE_MAX_BUFFERED_BYTES + 1)})
            codec.buffer_send(oversized)
            self.assertEqual(codec.buffered_frames, 1)
            self.assertEqual(codec.stats.send_calls, 1)
            codec.flush()
            self.assertEqual(codec.stats.send_calls, 2)
        finally:
            self._close(left, peer, thread, finished)
        frames = self._decode(store["data"])
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(frames[1].body["pad"]), COALESCE_MAX_BUFFERED_BYTES + 1)

    def test_stats_merge_and_serialize_the_new_counter(self):
        left, right = socketpair()
        codec = FrameCodec(left)
        codec.buffer_send(Frame("bucket", {}))
        codec.flush()
        codec.send(Frame("seal", {}))
        total = WireStats()
        total.merge(codec.stats)
        self.assertEqual(total.send_calls, 2)
        self.assertEqual(total.to_json()["send_calls"], 2)
        left.close()
        right.close()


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
            shards = ShardLedger(dataset).assign(window.tickets, 3)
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
