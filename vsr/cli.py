"""Command-line lip reader for files. Useful on a Linux desktop later."""

from __future__ import annotations

import argparse
import json
import sys

from vsr.pipeline import LipReader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read lips from a video file. Audio is ignored."
    )
    parser.add_argument("video", help="Path to a video of a person speaking or mouthing")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args(argv)

    reader = LipReader()
    try:
        result = reader.recognize_video(args.video)
    finally:
        reader.close()

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.text)
        print(
            f"# frames={result.frames} faces={result.faces_detected} "
            f"duration={result.duration_s:.2f}s",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
