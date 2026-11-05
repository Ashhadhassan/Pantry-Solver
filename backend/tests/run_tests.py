"""Test runner script to avoid PowerShell inline quoting issues."""
import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root_dir))

import pytest

if __name__ == "__main__":
    ret = pytest.main(["backend/tests/test_api.py", "-v", "-s"])
    sys.exit(ret)
