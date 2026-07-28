"""Download the detector weights.

Kept in Python rather than a shell script so the same command works during a
Railway build, in Docker, and on a laptop - none of which reliably ship curl.

    python -m hidenum.fetch_model
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

from hidenum.plate_blur import MODEL_PATH, MODEL_URL


def download(target: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    if target.exists():
        print(f"{target} already there ({target.stat().st_size / 1e6:.0f} MB), skipping")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")

    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)

    # Only take the final name once the bytes are all there, so an interrupted
    # build can not leave a truncated model that fails at inference time.
    partial.rename(target)
    print(f"saved {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return target


if __name__ == "__main__":
    try:
        download()
    except Exception as error:  # noqa: BLE001 - surface the reason and fail the build
        print(f"failed to download model: {error}", file=sys.stderr)
        raise SystemExit(1)
