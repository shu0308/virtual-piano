"""Download the MediaPipe models this project needs into models/.

The .task files are binary blobs (7.5 MB for hand_landmarker) and are ignored by
git, so every clone fetches them once with this script.
"""

import argparse
from pathlib import Path
import urllib.request

MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
}


def fetch(name: str, target_dir: Path) -> Path:
    url = MODELS[name]
    target = target_dir / name
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"{target} already present ({target.stat().st_size / 1e6:.1f} MB)")
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name} ...")
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:
        handle.write(response.read())
    print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("models"))
    args = parser.parse_args()
    for name in MODELS:
        fetch(name, args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
