"""Run the whole study: python run.py

Processes every scan in the scans folder, runs the tests for every research question,
writes the summary and opens the viewer. `python run.py --help` lists the other commands.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mswm.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
