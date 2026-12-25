"""Shared sandbox guard plus the strict, reviewed voice-test boundary."""
import sys
from pathlib import Path
for _parent in Path(__file__).resolve().parents:
    _shared = _parent / 'scripts/tests/mutation-guard'
    if (_shared / 'guard.py').is_file():
        sys.path.insert(0, str(_shared))
        break
else:
    raise RuntimeError('shared mutation guard missing')
from guard import *
install(profile=None)

# Keep child processes, DNS, live-state reads and non-fixture writes denied.
_voice_tests = _parent / 'projects/realtime-voice/tests'
sys.path.insert(0, str(_voice_tests))
from voice_boundary import install
install()

if __name__ == '__main__':
    raise SystemExit(main())
