"""Feed a synthetic TapEvent sequence to a UI without a camera."""

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
from time import perf_counter, sleep

from src.core.types import TapEvent


def load_events(path: Path) -> list[TapEvent]:
    return [TapEvent(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def replay(path: Path) -> Iterator[TapEvent]:
    events = load_events(path)
    start = perf_counter()
    for event in events:
        remaining = start + event.ts - perf_counter()
        if remaining > 0:
            sleep(remaining)
        yield event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("fixtures/tap-events.json"))
    args = parser.parse_args()
    for event in replay(args.input):
        print(f"{event.ts:.3f}s  key_id={event.key_id}  finger={event.finger}", flush=True)


if __name__ == "__main__":
    main()
