"""Product entry points for training, inspection, and verified resume."""

import argparse
from pathlib import Path
import sys
from typing import Any, Callable

from .audit.journal import EventJournal
from .audit.attempts import AttemptLedger
from .audit.comparison import TrajectoryComparison
from .audit.coverage import CoverageAudit
from .audit.explain import GradientExplainer
from .audit.profile import TrainingProfile
from .audit.precision import PrecisionReference
from .audit.receipt import ReceiptReader
from .audit.reference import ReferenceRunner
from .checkpoint import SnapshotRef, SnapshotStore
from .checkpoint.inventory import take_inventory
from .checkpoint.transfer import check_export, export_checkpoint, import_checkpoint
from .codec import canonical, decode, fields, integer, limited_read
from .config import Config
from .data import Cursor, Sample, open_dataset, write_dataset
from .data.dataset import MAX_DATASET_BYTES, MAX_ROWS, MAX_WIDTH
from .data.preview import PlanPreview
from .errors import MeshError
from .formats import normalize_state_format
from .trainer.engine import Trainer


def show(document: Any) -> None:
    print(canonical(document).decode("utf-8"), flush=True)


def _run(args: argparse.Namespace) -> int:
    config = Config.load(args.config) if args.config is not None else None
    state_format = None if args.state_format is None else normalize_state_format(args.state_format)
    trainer = Trainer(args.workspace, args.dataset, config, state_format=state_format)
    if args.verified:
        if args.run_id is not None:
            raise MeshError("verified resume reuses the committed run identity")
        result = trainer.resume_verified(max_windows=args.max_windows)
    else:
        result = trainer.run(max_windows=args.max_windows, run_id=args.run_id)
    show(result.to_json())
    return 0


def _inspect(args: argparse.Namespace) -> int:
    reader = ReceiptReader(SnapshotStore(args.workspace))
    if args.generation is None and args.step is None:
        show(reader.inspect(tensors=args.tensors))
    else:
        row = reader.at(generation=args.generation, step=args.step)
        show(reader.describe(row, tensors=args.tensors))
    return 0


def _convert(args: argparse.Namespace) -> int:
    store = SnapshotStore(args.workspace)
    state_format = normalize_state_format(args.format)
    with store.writer():
        head = store.head()
        if head is None:
            raise MeshError("conversion requires a committed workspace")
        if args.generation is not None:
            target = next(
                (ref for ref in _lineage(store, head) if ref.generation == args.generation), None,
            )
            if target is None:
                raise MeshError("requested generation is not visible")
            selected = store.rewrite_state_format(target, state_format)
        else:
            selected = store.rewrite_state_format(head, state_format)
    show({
        "generation": selected.ref.generation, "snapshot_sha256": selected.ref.digest,
        "state_format": selected.state_format, "state_files": list(selected.state_available),
        "state_sha256": selected.state_digest, "head": head.to_json(),
    })
    return 0


def _lineage(store: SnapshotStore, head: SnapshotRef) -> list[SnapshotRef]:
    chain = []
    current: SnapshotRef | None = head
    while current is not None:
        chain.append(current)
        current = store.manifest(current).parent
    return chain


def _follow(args: argparse.Namespace) -> int:
    reader = ReceiptReader(SnapshotStore(args.workspace))
    output = [row.to_json() for row in reader.follow(after=args.after, limit=args.limit)]
    last = args.after if not output else output[-1]["generation"]
    show({"receipts": output, "next": last})
    return 0


def _events(args: argparse.Namespace) -> int:
    limit = integer(args.limit, "event limit", 1, 10_000)
    rows = []
    for event in EventJournal.read(args.workspace, after=args.after):
        rows.append(event.to_v1())
        if len(rows) == limit:
            break
    last = args.after if not rows else rows[-1]["sequence"]
    show({"events": rows, "next": last})
    return 0


def _verify(args: argparse.Namespace) -> int:
    dataset = open_dataset(args.dataset)
    store = SnapshotStore(args.workspace)
    head = store.head()
    settings = {"atol": args.absolute_tolerance, "rtol": args.relative_tolerance}
    reference = ReferenceRunner(dataset, **settings) if args.precision is None else PrecisionReference(
        dataset, precision=args.precision, **settings,
    )
    diff = reference.compare(store, head=head)
    show({
        "equivalent": diff is None, "head": None if head is None else head.to_json(),
        "difference": None if diff is None else diff.to_json(),
    })
    return 0 if diff is None else 1


def _profile(args: argparse.Namespace) -> int:
    show(TrainingProfile(args.workspace).summary())
    return 0


def _compare(args: argparse.Namespace) -> int:
    compare = TrajectoryComparison(atol=args.absolute_tolerance, rtol=args.relative_tolerance)
    result = compare.compare(SnapshotStore(args.workspace), SnapshotStore(args.other), through=args.through)
    show(result.to_json())
    return 0 if result.equivalent else 1


def _coverage(args: argparse.Namespace) -> int:
    audit = CoverageAudit(open_dataset(args.dataset), SnapshotStore(args.workspace))
    report = audit.check(through=args.through, detail_limit=args.limit)
    show(report)
    return 0 if report["verified"] else 1


def _inventory(args: argparse.Namespace) -> int:
    report = take_inventory(SnapshotStore(args.workspace))
    show(report.to_json())
    return 0 if report.consistent else 1


def _explain(args: argparse.Namespace) -> int:
    explanation = GradientExplainer(open_dataset(args.dataset), SnapshotStore(args.workspace)).explain(
        generation=args.generation, tensor=args.tensor, address=tuple(args.coordinate), precision=args.precision,
    )
    show(explanation.to_json(limit=integer(args.limit, "explanation limit", 0, 8192)))
    return 0


def _attempts(args: argparse.Namespace) -> int:
    ledger = AttemptLedger(SnapshotStore(args.workspace)).scan()
    result = ledger.summary(generation=args.generation, limit=args.limit)
    show(result)
    return 0 if result["discrepancies"] == 0 else 1


def _preview(args: argparse.Namespace) -> int:
    dataset = open_dataset(args.dataset)
    config = Config() if args.config is None else Config.load(args.config)
    planner = PlanPreview(dataset, config.plan(dataset))
    rows = planner.inspect(Cursor(args.epoch, args.ordinal), windows=args.windows,
                           worker_counts=tuple(args.workers or (2, 3)))
    show({
        "dataset": dataset.identity.to_v1(), "windows": [row.to_json(ordinals=args.ordinals) for row in rows],
    })
    return 0


def _checkpoint(args: argparse.Namespace) -> int:
    if args.action == "export":
        data = export_checkpoint(SnapshotStore(args.workspace), args.path, generation=args.generation)
    else:
        required = None if args.dataset is None else open_dataset(args.dataset).identity.fingerprint
        if args.action == "check":
            data = check_export(args.path, required_dataset=required)
        else:
            data = import_checkpoint(args.path, SnapshotStore(args.workspace), required_dataset=required)
    show(data.to_v1())
    return 0


def _dataset(args: argparse.Namespace) -> int:
    if args.action == "read":
        show(open_dataset(args.path).identity.to_v1())
        return 0
    doc = fields(
        decode(limited_read(args.input, MAX_DATASET_BYTES)),
        ("name", "feature_width", "records"), "dataset source",
    )
    width = integer(doc["feature_width"], "feature width", 1, MAX_WIDTH)
    if not isinstance(doc["records"], list) or not 1 <= len(doc["records"]) <= MAX_ROWS:
        raise MeshError("dataset source records are outside v1 bounds")
    rows = tuple(Sample.from_json(value, width) for value in doc["records"])
    result = write_dataset(args.path, label=doc["name"], width=width, samples=rows)
    show(result.to_v1())
    return 0


def _action(sub: Any, command: str, help_text: str, function: Callable[[argparse.Namespace], int]) -> Any:
    parser = sub.add_parser(command, help=help_text)
    parser.set_defaults(callback=function)
    return parser


def _workspace(parser: Any) -> Any:
    parser.add_argument("--workspace", type=Path, required=True)
    return parser


def _page(parser: Any) -> None:
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)


def _tolerance(parser: Any) -> None:
    parser.add_argument("--absolute-tolerance", type=float, default=1e-10)
    parser.add_argument("--relative-tolerance", type=float, default=1e-9)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gradmesh", description="Run local elastic CPU training")
    sub = parser.add_subparsers(dest="command", required=True)
    run = _workspace(_action(sub, "train", "start or resume data-parallel training", _run))
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--config", type=Path)
    run.add_argument("--max-windows", type=int)
    run.add_argument("--run-id")
    run.add_argument(
        "--state-format", choices=("json-v1", "binary-v2"),
        help="durable state representation for newly committed snapshots (default: config or json-v1)",
    )
    run.add_argument("--verified", action="store_true", help="require an equivalent existing checkpoint chain")
    inspect = _workspace(_action(sub, "inspect", "read an existing committed checkpoint", _inspect))
    inspect.add_argument("--generation", type=int)
    inspect.add_argument("--step", type=int)
    inspect.add_argument("--tensors", action="store_true")
    convert = _workspace(_action(sub, "convert", "rewrite a committed state as json-v1 or binary-v2", _convert))
    convert.add_argument("--generation", type=int, help="generation to convert (default: HEAD)")
    convert.add_argument("--format", required=True, choices=("json-v1", "binary-v2"))
    _page(_workspace(_action(sub, "receipts", "read committed step receipts in ascending order", _follow)))
    _page(_workspace(_action(sub, "events", "read local attempt evidence", _events)))
    verify = _workspace(_action(sub, "verify", "compare committed history against a single-process reference", _verify))
    verify.add_argument("--dataset", type=Path, required=True)
    verify.add_argument("--precision", type=int, help="use this many decimal digits for an independent step")
    _tolerance(verify)
    comparison = _workspace(_action(sub, "compare", "compare two actual committed training trajectories", _compare))
    comparison.add_argument("--other", type=Path, required=True)
    comparison.add_argument("--through", type=int)
    _tolerance(comparison)
    coverage = _workspace(_action(sub, "coverage", "audit committed sample spans and weight by epoch", _coverage))
    coverage.add_argument("--dataset", type=Path, required=True)
    coverage.add_argument("--through", type=int)
    coverage.add_argument("--limit", type=int, default=32)
    _workspace(_action(sub, "inventory", "inspect snapshot reachability and group counter health", _inventory))
    explain = _workspace(_action(sub, "explain", "show gradient contributions to a committed coordinate", _explain))
    explain.add_argument("--dataset", type=Path, required=True)
    explain.add_argument("--generation", type=int, required=True)
    explain.add_argument("--tensor", required=True)
    explain.add_argument("--coordinate", action="append", type=int, required=True)
    explain.add_argument("--precision", type=int)
    explain.add_argument("--limit", type=int, default=32)
    _workspace(_action(sub, "profile", "summarize actual IPC and worker timings", _profile))
    attempts = _workspace(_action(sub, "attempts", "reconcile attempt events with committed receipts", _attempts))
    attempts.add_argument("--generation", type=int)
    attempts.add_argument("--limit", type=int, default=100)
    preview = _action(sub, "plan", "preview v1 windows and rank ownership", _preview)
    preview.add_argument("--dataset", type=Path, required=True)
    preview.add_argument("--config", type=Path)
    preview.add_argument("--workers", action="append", type=int)
    preview.add_argument("--windows", type=int, default=4)
    preview.add_argument("--epoch", type=int, default=0)
    preview.add_argument("--ordinal", type=int, default=0)
    preview.add_argument("--ordinals", action="store_true")
    dataset = _action(sub, "dataset", "read or write a v1 dataset", _dataset)
    mode = dataset.add_subparsers(dest="action", required=True)
    mode.add_parser("read").add_argument("path", type=Path)
    make = mode.add_parser("write")
    make.add_argument("path", type=Path)
    make.add_argument("input", type=Path)
    checkpoints = _action(sub, "checkpoint", "transfer a v1 committed snapshot lineage", _checkpoint)
    actions = checkpoints.add_subparsers(dest="action", required=True)
    exporter = _workspace(actions.add_parser("export"))
    exporter.add_argument("path", type=Path)
    exporter.add_argument("--generation", type=int)
    check = actions.add_parser("check")
    check.add_argument("path", type=Path)
    check.add_argument("--dataset", type=Path)
    importer = _workspace(actions.add_parser("import"))
    importer.add_argument("path", type=Path)
    importer.add_argument("--dataset", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.callback(args)
    except (MeshError, OSError, ArithmeticError) as exc:
        show_error = {"error": type(exc).__name__, "message": str(exc)}
        print(canonical(show_error).decode("utf-8"), file=sys.stderr)
        return 2
