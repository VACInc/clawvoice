#!/bin/bash
# Stage only the executable needed inside the repo's offline network namespace.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p rust/target
stage=$(mktemp -d "$PWD/rust/target/e2e.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
if [[ "$*" != "--mode python" && "$*" != "--mode=python" ]]; then
    mkdir "$stage/release"
    cp "${CARGO_TARGET_DIR:-rust/target}/release/tars-realtime-shim" "$stage/release/"
fi
../../scripts/tests/mutation-guard/run.sh /bin/bash -ec '
    cd projects/tars-realtime-shim
    export CARGO_TARGET_DIR="$1"
    shift
    export ORT_DYLIB_PATH
    ORT_DYLIB_PATH=$(realpath .venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so.*)
    exec .venv/bin/python -Bu tests/e2e/run.py "$@"
' e2e "$stage" "$@"
