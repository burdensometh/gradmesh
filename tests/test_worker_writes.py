"""Worker-side coalesced gradient writes over a real length-prefixed channel."""

from pathlib import Path
from socket import socketpair
from tempfile import TemporaryDirectory
import threading
import unittest

from gradmesh.checkpoint import SnapshotStore
from gradmesh.collective.inbox import FrameInbox
from gradmesh.collective.messages import WorkAssignment
from gradmesh.collective.protocol import Address, Member, Round
from gradmesh.collective.wire import Frame, FrameCodec, WireStats
from gradmesh.config import Config, Execution
from gradmesh.data import ShardLedger, WindowPlanner, open_dataset, write_dataset
from gradmesh.group.gate import StateClaim
from gradmesh.group.worker import WorkerState
from gradmesh.trainer.state import TrainingState

from support import write_fixture


class CountingSocket:
    """Counts raw socket writes so coalescing is measured below the frame layer."""

    def __init__(self, socket_):
        self._socket = socket_
        self.send_calls = 0

    def sendall(self, data):
        self.send_calls += 1
        return self._socket.sendall(data)

    def settimeout(self, value):
        return self._socket.settimeout(value)

    def recv(self, size):
        return self._socket.recv(size)

    def recv_into(self, view):
        return self._socket.recv_into(view)

    def close(self):
        return self._socket.close()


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


class WorkerCoalescingTests(unittest.TestCase):
    def _prepare(self, root: Path, *, bucket_size: int):
        data = root / "data"
        write_fixture(data)
        dataset = open_dataset(data)
        config = Config(
            kind="tanh-mlp", hidden=3, epochs=2, window_size=4, microbatch_size=2,
            execution=Execution(workers=3, min_workers=2, bucket_size=bucket_size),
        )
        state = TrainingState.initial("coalesce-run", config.plan(dataset))
        store = SnapshotStore(root / "work")
        with store.writer():
            snapshot = store.publish(state, parent=None, receipt=None)
        return dataset, state, StateClaim.of(snapshot)

    def _reduce_once(self, root: Path, bucket_size: int):
        dataset, state, claim = self._prepare(root, bucket_size=bucket_size)
        member = Member(1, 0, 1)
        host, worker_socket = socketpair()
        try:
            counting = CountingSocket(worker_socket)
            channel = FrameCodec(counting)
            worker = WorkerState(channel, member, dataset, None)
            worker.install(Frame(
                "prepare",
                {"member": member.to_json(), "claim": claim.to_json(), "training_state": state.to_v1()},
            ))
            store = {}
            finished = threading.Event()
            thread = threading.Thread(target=_drain, args=(host, store, finished))
            thread.start()
            planner = WindowPlanner(
                dataset, seed=state.plan.seed, epochs=state.plan.epochs,
                window=state.plan.window_size, microbatch=state.plan.microbatch_size,
            )
            window = planner.plan(state.cursor)
            shards = ShardLedger(dataset).assign(window.microbatches[0], 3)
            address = Address(Round(state.run_id, 1, "attempt-1", 1, 0, state.fingerprint), member)
            assignment = WorkAssignment(address, 3, bucket_size, shards[0].tickets).to_frame()

            writes_before = counting.send_calls
            worker.reduce(assignment)
            writes_during = counting.send_calls - writes_before
            finished.set()
            thread.join()

            frames = [frame for frame in _feed_frames(store["data"]) if frame.kind != "ready"]
            return state, channel, writes_during, frames
        finally:
            host.close()
            worker_socket.close()

    def test_small_buckets_halve_write_calls_without_changing_frames(self):
        with TemporaryDirectory() as root:
            state, channel, writes, frames = self._reduce_once(Path(root), bucket_size=1)
            parameter_count = state.plan.model.parameter_count
            bucket_frames = sum(frame.kind == "bucket" for frame in frames)
            self.assertEqual(bucket_frames, parameter_count)
            self.assertEqual([frame.kind for frame in frames],
                             ["bucket"] * parameter_count + ["seal"])
            self.assertEqual([frame.body["index"] for frame in frames[:-1]],
                             list(range(parameter_count)))
            # One coalesced bucket write plus one seal write replaces one
            # write per bucket plus one seal write.
            self.assertEqual(writes, 2)
            self.assertLessEqual(writes, (bucket_frames + 1) // 2)
            # Stats cover the readiness frame plus this round's frames.
            self.assertEqual(channel.stats.sent_frames, 1 + parameter_count + 1)
            self.assertEqual(channel.stats.send_calls, 1 + writes)

    def test_wide_buckets_keep_identical_frame_logic(self):
        with TemporaryDirectory() as root:
            state, channel, writes, frames = self._reduce_once(Path(root), bucket_size=64)
            parameter_count = state.plan.model.parameter_count
            self.assertEqual([frame.kind for frame in frames], ["bucket", "seal"])
            self.assertEqual(frames[0].body["index"], 0)
            self.assertEqual(len(frames[0].body["vector"]), parameter_count)
            self.assertEqual(writes, 2)
            self.assertEqual(channel.stats.sent_frames, 3)
            self.assertEqual(channel.stats.send_calls, 3)
