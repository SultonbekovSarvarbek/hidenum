"""Blur plates on local files, without going through Telegram.

    python -m hidenum.cli photo.jpg another.jpg -o out/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hidenum.plate_blur import hide_plates


def main() -> None:
    parser = argparse.ArgumentParser(description="Blur licence plates on photos")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=Path("out"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        result = hide_plates(path.read_bytes())
        target = args.out / f"{path.stem}_hidden.jpg"
        target.write_bytes(result.image)
        print(f"{path.name}: {result.plates_found} plate(s) -> {target}")


if __name__ == "__main__":
    main()
