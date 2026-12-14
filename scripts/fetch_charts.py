"""Download the public-domain charts used by the demo.

All files come from The Mutopia Project, which distributes public-domain and
Creative-Commons editions; see assets/charts/CREDITS.md for per-file sources.
"""

import argparse
from pathlib import Path
import urllib.request

CHARTS = {
    "ode.mid": "https://www.mutopiaproject.org/ftp/BeethovenLv/ode/ode.mid",
    "minuet.mid": "https://www.mutopiaproject.org/ftp/BachJS/BWVAnh118/BWV-118/BWV-118.mid",
    "greensleeves.mid": "https://www.mutopiaproject.org/ftp/Traditional/greensleeves/greensleeves.mid",
    "amazing.mid": "https://www.mutopiaproject.org/ftp/Traditional/amazing-mutopia/amazing-mutopia.mid",
}


def fetch(name: str, target_dir: Path) -> Path:
    target = target_dir / name
    if target.exists() and target.stat().st_size > 200:
        print(f"{target} already present ({target.stat().st_size} bytes)")
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name} ...")
    with urllib.request.urlopen(CHARTS[name], timeout=60) as response:
        target.write_bytes(response.read())
    print(f"{target} ({target.stat().st_size} bytes)")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("assets/charts"))
    args = parser.parse_args()
    for name in CHARTS:
        fetch(name, args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
