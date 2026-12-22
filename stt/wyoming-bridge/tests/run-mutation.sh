#!/bin/sh
# Hermetic: fake STT HTTP, no network. Reuses the speaker-id venv (wyoming + aiohttp).
set -eu
cd "$(dirname "$0")/.."
"${BRIDGE_TEST_PYTHON:-../../speaker-id/.venv/bin/python}" -B tests/test_bridge_names.py
"${BRIDGE_TEST_PYTHON:-../../speaker-id/.venv/bin/python}" -OB tests/test_probe.py
