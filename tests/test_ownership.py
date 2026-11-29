from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gradmesh.collective.messages import WorkAssignment
from gradmesh.collective.protocol import Address, Member, Round
from gradmesh.data import Sample, ShardLedger, WindowPlanner, open_dataset, write_dataset
from gradmesh.data.plan import Cursor
from gradmesh.errors import ProtocolError
from gradmesh.group.ownership import WorkerOwnership
from gradmesh.trainer.state import TrainingState

from support import settings


def skew_dataset(root):
    rows = [Sample(f"heavy-{i}", tuple((column, 0.5) for column in range(6)), 1.0, 1.0)
            for i in range(3)]
    rows += [Sample(f"light-{i}", ((0, 0.25),), 0.5, 1.0) for i in range(3)]
    rows += [Sample(f"skip-{i}", tuple((column, 0.1) for column in range(6)), 0.0, 0.0)
             for i in range(2)]
    write_dataset(root, label="skewed", width=6, samples=rows)
    return open_dataset(root)


class WorkerOwnershipTests(unittest.TestCase):
    def _build(self, dataset, rank, *, workers, window_size=8, microbatch_size=8):
        config = settings(workers=workers, window_size=window_size, microbatch_size=microbatch_size)
        plan = config.plan(dataset)
        state = TrainingState.initial("run-ownership", plan)
        member = Member(1, rank, 100 + rank)
        ownership = WorkerOwnership(dataset, member, state)
        round_key = Round(state.run_id, 1, "attempt-1", state.step + 1, 0, state.fingerprint)
        return ownership, member, round_key

    def test_worker_accepts_the_load_balanced_partition_for_every_rank(self):
        with TemporaryDirectory() as directory:
            dataset = skew_dataset(Path(directory) / "data")
            seed = settings().seed
            batch = WindowPlanner(dataset, seed=seed, epochs=2, window=8, microbatch=8).plan(Cursor()).tickets
            partitions = ShardLedger(dataset).assign(batch, 3)
            # At least one rank owns a non-prefix set, proving this is not the old span rule.
            self.assertTrue(
                any(shard.tickets and shard.tickets[0].ordinal != shard.rank for shard in partitions)
            )
            for rank in range(3):
                ownership, member, round_key = self._build(dataset, rank, workers=3)
                assignment = WorkAssignment(Address(round_key, member), 3, 16, partitions[rank].tickets)
                self.assertEqual(ownership.accept(assignment), partitions[rank].tickets)

    def test_worker_rejects_tickets_owned_by_another_rank(self):
        with TemporaryDirectory() as directory:
            dataset = skew_dataset(Path(directory) / "data")
            seed = settings().seed
            batch = WindowPlanner(dataset, seed=seed, epochs=2, window=8, microbatch=8).plan(Cursor()).tickets
            partitions = ShardLedger(dataset).assign(batch, 3)
            ownership, member, round_key = self._build(dataset, 0, workers=3)
            foreign = next(shard.tickets for shard in partitions if shard.rank == 1 and shard.tickets)
            with self.assertRaisesRegex(ProtocolError, "authorized"):
                ownership.accept(WorkAssignment(Address(round_key, member), 3, 16, foreign))

    def test_empty_rank_accepts_no_tickets_and_rejects_a_stolen_ticket(self):
        with TemporaryDirectory() as directory:
            dataset = skew_dataset(Path(directory) / "data")
            seed = settings().seed
            batch = WindowPlanner(dataset, seed=seed, epochs=2, window=2, microbatch=2).plan(Cursor()).tickets
            partitions = ShardLedger(dataset).assign(batch, 4)
            empty_ranks = [shard.rank for shard in partitions if not shard.tickets]
            self.assertTrue(empty_ranks)
            stolen = next(shard.tickets for shard in partitions if shard.tickets)[:1]
            for rank in empty_ranks:
                authorized_owner, member, round_key = self._build(
                    dataset, rank, workers=4, window_size=2, microbatch_size=2,
                )
                self.assertEqual(
                    authorized_owner.accept(WorkAssignment(Address(round_key, member), 4, 16, ())), (),
                )
                thief, thief_member, thief_round = self._build(
                    dataset, rank, workers=4, window_size=2, microbatch_size=2,
                )
                with self.assertRaisesRegex(ProtocolError, "authorized"):
                    thief.accept(WorkAssignment(Address(thief_round, thief_member), 4, 16, stolen))
