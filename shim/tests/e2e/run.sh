#!/bin/bash
# Stage only the executable needed inside the repo's offline network namespace.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p rust/target
stage=$(mktemp -d "$PWD/rust/target/e2e.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
if [[ "$*" != "--mode python" && "$*" != "--mode=python" ]]; then
    profile=release
    if [[ "$*" == "--mode regressions" || "$*" == "--mode=regressions" ]]; then
        profile=debug
    fi
    mkdir "$stage/$profile"
    cp "${CARGO_TARGET_DIR:-rust/target}/$profile/tars-realtime-shim" "$stage/$profile/"
fi
../../scripts/tests/mutation-guard/run.sh /bin/bash -ec '
    cd projects/tars-realtime-shim
    export CARGO_TARGET_DIR="$1"
    shift
    if [[ ! -d "$CARGO_TARGET_DIR/debug" ]]; then
        export ORT_DYLIB_PATH
        ORT_DYLIB_PATH=$(realpath .venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so.*)
    fi
    exec .venv/bin/python -Bu tests/e2e/run.py "$@"
' e2e "$stage" "$@"
