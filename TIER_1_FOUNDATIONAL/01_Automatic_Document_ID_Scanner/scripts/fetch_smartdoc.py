"""Download a bounded subset of the SmartDoc 2015 Challenge 1 frames.

The full archive is 1.0 GB and holds 24,889 frames from 150 handheld captures of
printed pages on five backgrounds. This script streams it once, keeps a fixed,
stratified subset of frames and the annotated page corners for them, and writes a
manifest that records the licence, the attribution and the exact selection. The
archive is never stored and nothing is committed to the repository.

* Dataset: https://github.com/jchazalon/smartdoc15-ch1-dataset
* Licence: CC BY 4.0 (see ``scripts/smartdoc.py`` for the full attribution)

Usage::

    python scripts/fetch_smartdoc.py
    python scripts/fetch_smartdoc.py --frames-per-clip 5 --stride 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import smartdoc  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "data" / "input" / "smartdoc"


def _progress(kept: int, downloaded: int) -> None:
    if kept % 10 == 0:
        print(f"  kept {kept:3d} frames, read {downloaded / 1e6:7.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="directory for the frames and the manifest")
    parser.add_argument("--frames-per-clip", type=int, default=smartdoc.FRAMES_PER_CLIP,
                        help="frames kept per capture clip")
    parser.add_argument("--stride", type=int, default=smartdoc.FRAME_STRIDE,
                        help="consider every Nth frame of a clip as a candidate")
    parser.add_argument("--candidates-per-clip", type=int,
                        default=smartdoc.CANDIDATES_PER_CLIP,
                        help="candidate frames kept per clip before the final selection")
    parser.add_argument("--no-checksum", action="store_true",
                        help="skip verifying the published SHA-256 of the archive")
    args = parser.parse_args()

    if args.frames_per_clip < 1:
        parser.error("--frames-per-clip must be at least 1")
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.candidates_per_clip < args.frames_per_clip:
        parser.error("--candidates-per-clip must be at least --frames-per-clip")

    expected = None
    if not args.no_checksum:
        expected = smartdoc.fetch_published_checksum()
        if expected is None:
            print("warning: published checksum unavailable; continuing without it")

    print(f"streaming {smartdoc.ARCHIVE_URL}")
    manifest = smartdoc.stream_subset(
        smartdoc.ARCHIVE_URL,
        args.out,
        frames_per_clip=args.frames_per_clip,
        stride=args.stride,
        candidates_per_clip=args.candidates_per_clip,
        expected_sha256=expected,
        progress=_progress,
    )

    selection = manifest["selection"]
    print(f"clips           : {selection['clips']}")
    print(f"frames kept     : {len(manifest['frames'])}")
    print(f"manifest        : {args.out / 'manifest.json'}")
    print(f"licence         : {manifest['licence']} ({manifest['licence_url']})")
    if expected is not None:
        print("checksum        : verified")


if __name__ == "__main__":
    main()
