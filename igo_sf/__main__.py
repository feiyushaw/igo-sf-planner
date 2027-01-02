"""Module entrypoint so `uv run python -m igo_sf --serve` works out of the box."""

from .cli import main

if __name__ == "__main__":
    main()
