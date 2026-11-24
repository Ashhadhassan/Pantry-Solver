"""Run the backend test suite: python backend/tests/run_tests.py"""

import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve().parent), "-q"]))
