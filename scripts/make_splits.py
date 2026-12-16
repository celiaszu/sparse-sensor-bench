"""Create splits/<system>.json: the train/val/test trajectory split and the train noise scale.

    python scripts/make_splits.py swe diff_react --data-dir data --out-dir splits

The split files are part of the protocol and are committed to git; regenerate them only
when the protocol changes.
"""
import argparse
import time
from pathlib import Path

from ssbench.data import SYSTEMS
from ssbench.forecast import SPLIT_SEED, create_split_file


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("systems", nargs="+", choices=sorted(SYSTEMS))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="splits")
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = p.parse_args()
    for system in args.systems:
        start = time.time()
        out = Path(args.out_dir) / f"{system}.json"
        doc = create_split_file(system, args.data_dir, out, seed=args.seed)
        sizes = {k: len(doc[k]) for k in ("train", "val", "test")}
        print(f"{system}: {sizes}, noise_scale={doc['noise_scale'].round(5).tolist()} "
              f"-> {out} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
