"""Download the third-party OMR photographs used to test detection and rectification.

The images are the public sample sheets of the OMRChecker project (MIT
licence, https://github.com/Udayraj123/OMRChecker). They use several different
answer-sheet layouts, so they are used only to measure whether a page can be
found and rectified, never to measure grading accuracy.

These are community-contributed scans of real answer sheets, not synthetic
sheets. A scan can carry a student's name, roll number, class or an exam code
written on the page, and the people in those scans never agreed to anything
here. Nothing is downloaded unless the run asks for it: pass
``--accept-identifier-risk`` to acknowledge that, and do not commit what it
fetches or put crops of it in the repository.

    python evaluation/fetch_real_photos.py --accept-identifier-risk --out-dir data/real_photos
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

SOURCES = [
    "samples/community/Antibodyy/simple_omr_sheet.jpg",
    "samples/community/DomBrzezinski/photos/omr_survey_1.jpg",
    "samples/community/DomBrzezinski/photos/omr_survey_2.jpg",
    "samples/community/EricSoOSU/RTLSampleBubbleSheet.jpg",
    "samples/community/Sandeep-1507/omr-1.png",
    "samples/community/Sandeep-1507/omr-2.png",
    "samples/community/Sandeep-1507/omr-3.png",
    "samples/community/Shamanth/omr_sheet_01.png",
    "samples/community/UPSC-mock/answer_key.jpg",
    "samples/community/UPSC-mock/scan-angles/angle-1.jpg",
    "samples/community/UPSC-mock/scan-angles/angle-2.jpg",
    "samples/community/UPSC-mock/scan-angles/angle-3.jpg",
    "samples/community/UmarFarootAPS/scans/scan-type-1.jpg",
    "samples/community/UmarFarootAPS/scans/scan-type-2.jpg",
    "samples/community/celin-mampilly/MobileCamera/sheet1.jpg",
    "samples/community/dxuian/omrcollegesheet.jpg",
    "samples/community/ibrahimkilic/yes_no_questionnarie.jpg",
    "samples/community/samuelIkoli/waec_sample.jpeg",
    "samples/sample1/MobileCamera/sheet1.jpg",
    "samples/sample2/AdrianSample/adrian_omr.png",
    "samples/sample3/colored-thick-sheet/rgb-100-gsm.jpg",
    "samples/sample3/xeroxed-thin-sheet/grayscale-80-gsm.jpg",
    "samples/sample4/IMG_20201116_143512.jpg",
    "samples/sample4/IMG_20201116_150717658.jpg",
    "samples/sample4/IMG_20201116_150750830.jpg",
    "samples/sample5/ScanBatch1/camscanner-1.jpg",
    "samples/sample5/ScanBatch2/camscanner-2.jpg",
    "samples/sample6/doc-scans/sample_roll_01.jpg",
    "samples/sample6/doc-scans/sample_roll_02.jpg",
    "samples/sample6/doc-scans/sample_roll_03.jpg",
]

RAW_BASE = "https://raw.githubusercontent.com/Udayraj123/OMRChecker/master/"


def local_name(relative_path: str) -> str:
    return relative_path.replace("/", "_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/real_photos")
    parser.add_argument("--manifest", default="evaluation/real_photo_sources.json")
    parser.add_argument(
        "--accept-identifier-risk",
        action="store_true",
        help="download the community scans, which may show a student's name or roll number",
    )
    args = parser.parse_args()

    if not args.accept_identifier_risk:
        print(
            "refusing to download the community answer-sheet scans: they are real "
            "scans and may carry student names or roll numbers. Pass "
            "--accept-identifier-risk if you have read that and still want them. "
            "Keep the files out of the repository.",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for relative in SOURCES:
        target = out_dir / local_name(relative)
        if not target.exists():
            with urllib.request.urlopen(RAW_BASE + relative, timeout=60) as response:
                target.write_bytes(response.read())
        manifest.append({"file": target.name, "source": RAW_BASE + relative})
        print(f"{target.name} ({target.stat().st_size} bytes)")

    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(manifest)} images in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
