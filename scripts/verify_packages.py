"""Repack predictions with the organizer's script without changing saved artifacts."""

import argparse
import filecmp
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("experiments/hybrid/final", "experiments/round4", "solution")


def compare_rebuild(rebuilt: Path) -> None:
    for name in ("submission.csv", "submission-top10.txt"):
        expected = ROOT / "solution" / name
        actual = rebuilt / name
        if not actual.is_file() or expected.samefile(actual):
            raise SystemExit(f"Expected a separate rebuilt file: {actual}")
        if not filecmp.cmp(expected, actual, shallow=False):
            raise SystemExit(f"Byte mismatch: {actual}")
        digest = hashlib.sha256()
        with actual.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        print(f"{name}: identical, SHA-256 {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-r5", type=Path, help="Compare rebuilt CSV and TXT with the saved R5 files"
    )
    args = parser.parse_args()
    if args.compare_r5 is not None:
        compare_rebuild(args.compare_r5)
        return
    with tempfile.TemporaryDirectory() as tmp:
        for i, folder in enumerate(FOLDERS):
            source = ROOT / folder
            package = Path(tmp) / f"{i}.txt"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "data/pack_submission.py"),
                    str(source / "submission.csv"),
                    "--candidates",
                    str(ROOT / "data/test.csv.gz"),
                    "--output",
                    str(package),
                ],
                check=True,
            )
            if package.read_bytes() != (source / "submission-top10.txt").read_bytes():
                raise SystemExit(f"Package mismatch: {folder}")
            print(f"{folder}: OK", flush=True)


if __name__ == "__main__":
    main()
