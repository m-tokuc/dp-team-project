"""Rebuild every Role 1 output from the original CSV with one command."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for script in ("data_check.py", "split_data.py", "write_report.py"):
        subprocess.run([sys.executable, str(root / script)], cwd=root, check=True)
    print("\nROLE 1 COMPLETE: data/, results/ and reports/ are ready for the team.")
