"""Module entrypoint so `python3 -m igo_sf --serve` works out of the box."""

from pathlib import Path
import sys

# Ensure repository root is importable when invoked as `python3 -m igo_sf`
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from run import main

if __name__ == "__main__":
    main()
