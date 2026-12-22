"""Run the MPS smoke checks and then the complete matched queue."""
import argparse
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("host", choices=("m4", "m5"))
host = parser.parse_args().host
root = Path(__file__).resolve().parent.parent
for flags in (["--smoke"], []):
    subprocess.run(
        [sys.executable, "-u", "D2/matched.py", host, *flags],
        cwd=root, check=True,
    )
