"""Prepare article excerpts and check saved extraction evidence."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
APE = ROOT / "01-ape/multi-domain"
FIXTURE = Path(__file__).resolve().parent / "ape"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured API for batch extraction.")
    parser.add_argument("--output", type=Path, default=ROOT / "demo-output/ape")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    packed = args.output / "batch-input.json"
    response = FIXTURE / "batch-output.json"

    subprocess.run([sys.executable, str(APE / "prepare_batch.py"),
                    "--manifest", str(FIXTURE / "batch-manifest.json"),
                    "--output", str(packed)], check=True)
    if args.live:
        response = args.output / "batch-output.json"
        subprocess.run([sys.executable, str(APE / "run_ape.py"), "batch",
                        "--input", str(packed), "--output", str(response)], check=True)
    checked = args.output / "batch-checked.json"
    subprocess.run([sys.executable, str(APE / "check_batch.py"), "--input", str(packed),
                    "--extractions", str(response), "--output", str(checked)], check=True)
    print(checked)


if __name__ == "__main__":
    main()
