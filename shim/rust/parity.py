"""Compatibility entry point for the process-level comparison."""
import os
from pathlib import Path
import sys

runner = Path(__file__).resolve().parents[1] / "tests/e2e/run.sh"
os.execv(runner, [runner, *sys.argv[1:]])
