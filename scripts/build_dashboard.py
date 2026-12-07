"""Regenerate dashboard.html (and data/describe.csv) from the data/ folder alone.

  python scripts/build_dashboard.py [--data data] [--out dashboard.html]
Runs on a laptop in well under a minute; no GPU and no dataset access are needed.
"""
import argparse
import os

from depthdash.dashboard import build

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DEPTHDASH_DATA", os.path.join(ROOT, "data")))
    ap.add_argument("--out", default=os.path.join(ROOT, "dashboard.html"))
    a = ap.parse_args()
    info = build(a.data, a.out)
    print(f"[dashboard] {info['path']}: {info['mb']:.1f} MB, {info['rows']} rows, {info['example_frames']} example frames")


if __name__ == "__main__":
    main()
