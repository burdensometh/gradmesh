# GradMesh

GradMesh runs real weighted CPU training in a local process group on Linux with Python 3.12. It supports least-squares linear regression and a small tanh MLP with float64 parameters, SGD, and momentum. The coordinator assigns immutable sample tickets to worker processes. Workers compute forward and backward passes, send gradient buckets and a coverage seal, and wait for the round result or a group restart.

```sh
python -m pip install .
gradmesh train --workspace var/demo --dataset fixtures/weighted --config configs/demo.toml
gradmesh inspect --workspace var/demo --tensors
gradmesh receipts --workspace var/demo --after 0 --limit 5
gradmesh verify --workspace var/demo --dataset fixtures/weighted
```

Start a run with `--max-windows 1` to stop at a committed boundary. Repeat the command with the same dataset and training configuration to resume. Worker count and bucket size may change between launches. To verify all committed history before starting workers, use `gradmesh train --verified`. The workspace supports one writer and concurrent readers.

## Training and failure semantics

Each epoch orders the existing sample IDs by the SHA-256 digest of `[seed, epoch, sample_id]` serialized as compact UTF-8 JSON, breaking ties by ID. The resulting global windows and microbatches are independent of worker count. Each worker gets a contiguous rank-owned span, including an explicit empty span when needed. Weight is the declared nonnegative sample weight. A worker contributes weighted gradient and loss numerators. The coordinator divides each by the total positive sample weight once per window. A window with zero total weight commits a skipped receipt and advances the dataset cursor. The optimizer step, parameters, and velocity stay at the prior values.

Workers identify both their group epoch and incarnation. Round identity includes the run, attempt, target step, microbatch, and input state fingerprint, with buckets indexed by the immutable parameter layout. Exact duplicate frames count once. A conflicting duplicate ends the current attempt. The coordinator accepts a seal only if its sample coverage, cardinality, and weight match the authorized rank span.

Each committed window atomically publishes one `HEAD` with parameter state, velocity, optimizer settings, data cursor and the receipt. Worker ACKs occur after publication. A worker loss detected before publication causes a new group epoch and a whole-window replay from `HEAD`. A lost ACK leaves the published update committed. Groups shrink by one worker per failed group, down to the configured minimum. Each worker independently installs and acknowledges the chosen snapshot, verifies its assigned tickets, and validates the aggregated gradient broadcast. All current identities must be ready before work begins. The attempt log is an observation stream. The published snapshot chain determines the training state.

### In-window microbatches

The coordinator also records the contiguous prefix of a window that every rank has fully reduced, in `prefix.v1.json` beside the workspace. Saving a prefix does not publish a snapshot, so the public `HEAD` keeps pointing at the previous complete window. The record holds the exact reduction accumulator (gradient sums and their corrections, per-microbatch weight, loss and active count), the ticket coverage and sample count of the completed prefix, and the identity of the input state and its parent snapshot.

When a coordinator exits after such a prefix and a later launch resumes, it can continue a different group on the remaining microbatches only. Before adopting the prefix it rebuilds the window from the committed `HEAD` and checks the run, dataset identity, input-state fingerprint, parent snapshot, cursor range, full-window ticket coverage, microbatch count, model layout, per-microbatch weight and active count. If the corresponding window has since been committed, or the identity does not match, the old prefix is discarded and the window runs from its first microbatch. An adopted prefix skips dispatch for its microbatches; each rank independently re-derives the same prefix coverage before reducing the rest. Normalization still happens once, after every microbatch is accumulated, and the whole step performs exactly one optimizer update. A prefix is cleared whenever its window commits (acknowledged or not).

Set `reuse_workers = true` in the execution settings to rebind healthy processes on a new group epoch. They clear the previous attempt, retain their process incarnation, and install the selected `HEAD` before accepting new assignments. The default replaces the whole group. If rebind fails, the attempted group is closed and the next retry starts fresh workers.

`gradmesh verify` uses an independent dense single-process reference. Ticket coverage, cursor, counts, and optimizer step must match exactly. Every committed loss, gradient coordinate, parameter, and velocity is compared with `abs(actual-expected) <= 1e-10 + 1e-9*abs(expected)`.

## V1 formats and inspection

- `fixtures/weighted` is an actual v1 input dataset. Each JSONL record has a stable ID, sorted sparse feature index/value pairs, target, and sample weight. The manifest records width, order version, record count and the SHA-256 of the original JSONL bytes.
- `gradmesh dataset write <destination> <definition.json>` writes the records and manifest using a staged directory. `gradmesh dataset read <destination>` verifies and reports the manifest.
- A workspace stores a `HEAD`, `group.v1.json`, an append-only `events.v1.jsonl`, an optional in-window `prefix.v1.json`, and immutable snapshot directories. A snapshot's `snapshot.v1.json` binds its `state.v1.json` and optional `receipt.v1.json` by SHA-256, and links to its exact parent. Tensor descriptors use named float64 layouts and explicit offsets. `receipts` paginates by commit generation. `inspect --step` selects an applied optimizer step, while `inspect --generation` can also select a skipped window.
- `fixtures/initial` and `fixtures/continued` contain native snapshots generated by `examples/make_fixtures.py`. `fixtures/frames` contains a v1 length-prefixed frame generated by the real encoder. The continued fixture includes two epochs and zero-weight skipped windows.

Use `gradmesh plan --dataset fixtures/weighted --workers 2 --workers 3` to see the same windows assigned to different rank counts. After a normal or faulted run, `gradmesh profile --workspace var/demo` summarizes measured round and process activity. `gradmesh attempts --workspace var/demo` reconciles the journal with the actual committed receipts, including a durable commit whose event was lost.

`gradmesh coverage` compares observed counts, weights, and coverage digests against the planned epochs. `gradmesh inventory` checks the committed object chain and reports unreachable objects. `gradmesh compare --workspace var/demo --other var/elastic` compares two stored trajectories across worker topologies. Use `gradmesh verify --precision 64` for a Decimal reference on cancellation-sensitive samples. Given an observed mismatch, `gradmesh explain --workspace var/demo --dataset fixtures/weighted --generation 1 --tensor hidden.weight --coordinate 0 --coordinate 2` reports each contributing ticket, its assigned rank, and the parameter and velocity before and after the update.

```sh
gradmesh checkpoint export --workspace var/demo var/archive --generation 2
gradmesh checkpoint check var/archive --dataset fixtures/weighted
gradmesh checkpoint import --workspace var/restored var/archive --dataset fixtures/weighted
gradmesh train --verified --workspace var/restored --dataset fixtures/weighted --config configs/demo.toml
```

A portable v1 export contains the selected committed lineage only. Import validates all objects and preserves the group epoch floor before installing the head.

## Reproduce

```sh
python -m unittest discover -s tests -v
python examples/train_and_recover.py
python benchmarks/hotspots.py
```

The demo executes an uninterrupted reference trajectory, kills one real worker while a gradient contribution is still outstanding, and runs a separate coordinator that exits immediately after durable HEAD publication. It verifies tensor equivalence and that restarting the coordinator resumes from the correct cursor. Fault hooks are explicit optional library arguments. They expose dispatch, received frame, prepared proposal, snapshot staging, publication, and coordinator readiness boundaries.

The attempt log also records `prefix_resumed` and `prefix_discarded` observations, and a `head_published` event distinguishes `microbatches` (the whole window), `reduced_microbatches` (the ones this attempt reduced), and `resumed_microbatches` (the ones adopted from the durable prefix). A resumed commit therefore reports fewer rounds than its window has microbatches without breaking `profile` or `attempts` reconstruction.

The benchmark compares small and large gradient buckets, measures mixed sparse per-rank work, and queries and verifies a chain of at least 256 windows. It reports IPC counts and bytes, collective and commit latency distributions, execution skew, checkpoint-read counters, peak Python allocations for audit, and independently verifies each trajectory.

`docker build -t gradmesh:local .` builds the product. `BASE_IMAGE` can select an existing Python 3.12 build base, and `OFFLINE_BUILD=1` uses an already installed setuptools and wheel with no dependency resolution.
