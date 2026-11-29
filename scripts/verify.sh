#!/bin/sh
# Use the installed package in an isolated Linux container.
set -eu
scratch=$(mktemp -d -t gradmesh-verify.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export PYTHONPYCACHEPREFIX="$scratch/cache"

run() {
    printf '\n%s\n' "$*"
    set +e
    "$@"
    code=$?
    set -e
    printf 'exit=%s\n' "$code"
    return "$code"
}

run python -VV
run python -m compileall -q src
run python -m unittest discover -s tests -v
run python examples/make_fixtures.py "$scratch/generated"
run diff -r fixtures "$scratch/generated"
run gradmesh dataset read fixtures/weighted
run gradmesh inspect --workspace fixtures/continued --generation 3
run gradmesh receipts --workspace fixtures/continued --after 3 --limit 2
run gradmesh verify --workspace fixtures/continued --dataset fixtures/weighted
run gradmesh verify --workspace fixtures/continued --dataset fixtures/weighted --precision 64
run gradmesh coverage --workspace fixtures/continued --dataset fixtures/weighted
run gradmesh inventory --workspace fixtures/continued
run gradmesh explain --workspace fixtures/continued --dataset fixtures/weighted --generation 2 --tensor hidden.weight --coordinate 0 --coordinate 0 --precision 64 --limit 2
run gradmesh plan --dataset fixtures/weighted --config configs/demo.toml --workers 2 --workers 3 --windows 1
run gradmesh checkpoint export --workspace fixtures/continued "$scratch/portable" --generation 2
run gradmesh checkpoint check "$scratch/portable" --dataset fixtures/weighted
run gradmesh checkpoint import --workspace "$scratch/restored" "$scratch/portable" --dataset fixtures/weighted
run gradmesh train --verified --workspace "$scratch/restored" --dataset fixtures/weighted --config configs/demo.toml
run gradmesh attempts --workspace "$scratch/restored" --limit 6
run gradmesh profile --workspace "$scratch/restored"
run gradmesh compare --workspace fixtures/continued --other "$scratch/restored"
run gradmesh train --workspace "$scratch/compact" --dataset fixtures/weighted --config configs/binary.toml --run-id compact
run gradmesh verify --workspace "$scratch/compact" --dataset fixtures/weighted
run gradmesh inspect --workspace "$scratch/compact" --tensors
run gradmesh convert --workspace "$scratch/compact" --format json-v1 --generation 1
run gradmesh inventory --workspace "$scratch/compact"
run gradmesh train --workspace "$scratch/plain" --dataset fixtures/weighted --config configs/binary.toml --state-format json-v1 --run-id compact
run gradmesh compare --workspace "$scratch/compact" --other "$scratch/plain"
run python examples/train_and_recover.py
run python benchmarks/hotspots.py --windows "${GRADMESH_BENCH_WINDOWS:-256}" --seed 19
