#!/bin/sh
# The sandbox may hide an intermediate uv runtime symlink. Reuse existing
# offline test dependencies only; never install packages or run a live service.
set -eu
cd "$(dirname "$0")/.."
if [ -n "${VOICE_SHIM_PYTHON:-}" ]; then
    test_python=$VOICE_SHIM_PYTHON
elif [ -x .venv/bin/python ]; then
    test_python=.venv/bin/python
else
    test_python=../speaker-id/.venv/bin/python
fi
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_auth_log.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_decisions.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_phone.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_phone_output.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_names.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_pronounce.py", run_name="__main__")'
"$test_python" -B -c 'import tests.net_guard, runpy; runpy.run_path("tests/test_transcribe_note.py", run_name="__main__")'
