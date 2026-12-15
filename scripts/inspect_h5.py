"""Print the structure of an HDF5 file (groups, datasets, shapes, dtypes).

Usage: python scripts/inspect_h5.py path/to/file.h5 [max_items]
"""
import sys

import h5py


def main(path: str, max_items: int = 12):
    shown = 0

    def visit(name, obj):
        nonlocal shown
        if shown >= max_items:
            return
        if isinstance(obj, h5py.Dataset):
            print(f"  {name}: shape={obj.shape} dtype={obj.dtype}")
            shown += 1

    with h5py.File(path, "r") as f:
        top = list(f.keys())
        print(f"{path}\n{len(top)} top-level keys, first few: {top[:5]}")
        f.visititems(visit)
        if shown >= max_items:
            print(f"  ... (stopped after {max_items} datasets)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
