"""Patient-grouped, class-stratified train/validation/test split.

Why this module exists
----------------------
The Chest X-Ray Images (Pneumonia) release ships a `train`/`val`/`test` folder
layout that should not be trusted as a benchmark split:

* the shipped validation set holds 16 images in total (0.3% of the corpus), so
  any threshold or hyper-parameter tuned on it is tuned on noise;
* images from the same patient appear in more than one shipped folder, which
  inflates test performance relative to a real held-out cohort.

This module therefore rebuilds the split from the full image pool: every image
is pooled regardless of its shipped folder, grouped by the patient/study index
encoded in its file name, and the groups (never the images) are assigned to
train/validation/test with a fixed seed. A group can only land in one split, so
no patient contributes images to two of them.

Patient identifiers
-------------------
The release does not ship patient metadata. Its file names do carry an index:

* `person<N>_bacteria_<k>.jpeg` / `person<N>_virus_<k>.jpeg` - pneumonia cases,
  `<N>` is the patient index and `<k>` a running image number;
* `IM-<N>-<k>.jpeg` / `NORMAL2-IM-<N>-<k>.jpeg` - normal cases, `<N>` is the
  study index.

`group_key_for_filename` reads that index and namespaces it by class
(`p<N>` / `n<N>`) so the two numbering schemes cannot collide. This is an
*inferred* grouping key, not a verified patient identifier: two different
patients whose studies were assigned the same index would be merged, and one
patient recorded under two indices would be split. The grouping is therefore a
strict improvement over image-level splitting, not a guarantee of zero patient
overlap.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

SPLIT_NAMES = ("train", "val", "test")
CLASS_NAMES = ("NORMAL", "PNEUMONIA")
_PERSON = re.compile(r"^person(\d+)_")
_STUDY = re.compile(r"^(?:NORMAL2-)?IM-(\d+)-")


def group_key_for_filename(filename: str) -> Tuple[str, bool]:
    """Return (group_key, inferred). `inferred` is False when no index was found."""
    stem = os.path.basename(filename)
    match = _PERSON.match(stem)
    if match:
        return "p" + match.group(1), True
    match = _STUDY.match(stem)
    if match:
        return "n" + match.group(1), True
    return "f:" + os.path.splitext(stem)[0], False


def collect_pool(data_root: str) -> List[Dict[str, object]]:
    """Pool every image under <data_root>/{train,val,test}/{NORMAL,PNEUMONIA}.

    The shipped folder is recorded in `source_split` for reporting only; it does
    not influence the new assignment.
    """
    pool: List[Dict[str, object]] = []
    for split in SPLIT_NAMES:
        for label_index, label in enumerate(CLASS_NAMES):
            directory = os.path.join(data_root, split, label)
            if not os.path.isdir(directory):
                continue
            for name in sorted(os.listdir(directory)):
                if name.startswith(".") or not name.lower().endswith((".jpeg", ".jpg", ".png")):
                    continue
                group, inferred = group_key_for_filename(name)
                pool.append(
                    {
                        "path": os.path.join(split, label, name),
                        "label": label_index,
                        "class": label,
                        "group": group,
                        "group_inferred": inferred,
                        "source_split": split,
                    }
                )
    if not pool:
        raise SystemExit(f"no images found under {data_root!r}; run src/fetch_data.py first")
    return pool


def _allocate(records: Sequence[Dict[str, object]], ratios: Sequence[float], rng: random.Random) -> List[List[int]]:
    """Assign whole groups of one class to splits, aiming at `ratios` of the images."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for position, record in enumerate(records):
        groups[record["group"]].append(position)  # type: ignore[index]

    keys = sorted(groups)
    rng.shuffle(keys)
    total = len(records)
    targets = [total * ratio for ratio in ratios]
    counts = [0] * len(ratios)
    assignment = [[] for _ in ratios]

    for key in keys:
        members = groups[key]
        # Give the group to the split furthest below its target share. Ties go to
        # the earlier split, which keeps the result reproducible.
        best = max(range(len(ratios)), key=lambda index: (targets[index] - counts[index], -index))
        assignment[best].extend(members)
        counts[best] += len(members)
    return assignment


def build_split(
    pool: Sequence[Dict[str, object]],
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[Dict[str, object]]]:
    """Group-level, class-stratified split with a fixed seed.

    Each class is allocated separately, so every split keeps roughly the corpus
    class balance. Determinism: the same `pool` and `seed` always produce the
    same assignment, on any machine and in any Python process.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")
    if len(ratios) != len(SPLIT_NAMES):
        raise ValueError(f"expected {len(SPLIT_NAMES)} ratios, got {len(ratios)}")

    by_class: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for record in pool:
        by_class[int(record["label"])].append(record)  # type: ignore[arg-type]

    result: Dict[str, List[Dict[str, object]]] = {name: [] for name in SPLIT_NAMES}
    for label in sorted(by_class):
        records = sorted(by_class[label], key=lambda item: str(item["path"]))
        rng = random.Random(seed * 100 + label)
        assignment = _allocate(records, ratios, rng)
        for name, positions in zip(SPLIT_NAMES, assignment):
            for position in positions:
                result[name].append(records[position])

    for name in SPLIT_NAMES:
        result[name].sort(key=lambda item: str(item["path"]))
    _check_no_group_leakage(result)
    return result


def _check_no_group_leakage(splits: Dict[str, List[Dict[str, object]]]) -> None:
    seen: Dict[str, str] = {}
    for name, records in splits.items():
        for record in records:
            group = str(record["group"])
            if group in seen and seen[group] != name:
                raise AssertionError(f"group {group} appears in both {seen[group]} and {name}")
            seen[group] = name


def summarize(splits: Dict[str, List[Dict[str, object]]]) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    for name, records in splits.items():
        per_class = defaultdict(int)
        groups = set()
        for record in records:
            per_class[str(record["class"])] += 1
            groups.add(str(record["group"]))
        summary[name] = {
            "images": len(records),
            "groups": len(groups),
            "per_class": {label: per_class[label] for label in CLASS_NAMES},
        }
    return summary


def save_split(
    path: str,
    splits: Dict[str, List[Dict[str, object]]],
    *,
    seed: int,
    ratios: Sequence[float],
    data_root: str,
    extra: Dict[str, object] | None = None,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "data_root": data_root,
        "seed": seed,
        "ratios": list(ratios),
        "split_names": list(SPLIT_NAMES),
        "class_names": list(CLASS_NAMES),
        "summary": summarize(splits),
        "splits": splits,
    }
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def load_split(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the patient-grouped, stratified split.")
    parser.add_argument("--data-root", default="data/input/chest_xray")
    parser.add_argument("--out", default="data/output/splits.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", default="0.70,0.15,0.15")
    args = parser.parse_args(argv)

    ratios = tuple(float(part) for part in args.ratios.split(","))
    pool = collect_pool(args.data_root)
    splits = build_split(pool, ratios=ratios, seed=args.seed)
    payload = save_split(args.out, splits, seed=args.seed, ratios=ratios, data_root=args.data_root)
    inferred = sum(1 for record in pool if record["group_inferred"])
    print(json.dumps({"images": len(pool), "groups_inferred_from_filenames": inferred,
                      "summary": payload["summary"]}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
