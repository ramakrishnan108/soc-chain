"""Run every step of this repository in order.

    python run_all.py              # all steps
    python run_all.py --from 4     # start at step 4 (earlier results are kept)
    python run_all.py --only 2     # one step

Each step is an ordinary script (NN_name.py) and can also be run on its own. Results go to
results/<step>/, the report to report.md and report.html.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = sorted(p for p in HERE.glob("[0-9][0-9]_*.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", type=int, default=1, help="first step to run")
    parser.add_argument("--only", type=int, help="run this step only")
    args = parser.parse_args()

    t_all = time.time()
    for script in SCRIPTS:
        number = int(script.name[:2])
        if args.only is not None and number != args.only:
            continue
        if number < args.start:
            continue
        print("\n=== %s ===" % script.name, flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, script.name], cwd=HERE, check=True)
        print("=== %s finished in %.0f s ===" % (script.name, time.time() - t0), flush=True)
    print("\nAll done in %.0f s." % (time.time() - t_all))


if __name__ == "__main__":
    main()
