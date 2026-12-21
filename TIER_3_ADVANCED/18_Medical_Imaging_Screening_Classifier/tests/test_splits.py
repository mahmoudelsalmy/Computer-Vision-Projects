"""Split tests: determinism, stratification, patient-group isolation.

These tests run on synthetic records and never touch the dataset, so they are
fast and usable in CI without a download.
"""

import json
import os

import pytest

from splits import (
    CLASS_NAMES,
    SPLIT_NAMES,
    build_split,
    collect_pool,
    group_key_for_filename,
    load_split,
    save_split,
    summarize,
)


def make_pool(n_normal=300, n_pneumonia=700, groups_per_class=(150, 200), seed=0):
    """Synthetic pool with several images per group, mirroring the real layout."""
    import random

    rng = random.Random(seed)
    pool = []
    for label, (count, groups) in enumerate(zip((n_normal, n_pneumonia), groups_per_class)):
        names = [f"g{label}_{index}" for index in range(groups)]
        for position in range(count):
            group = names[position % groups]
            pool.append(
                {
                    "path": f"train/{CLASS_NAMES[label]}/{group}_{position}.jpeg",
                    "label": label,
                    "class": CLASS_NAMES[label],
                    "group": group,
                    "group_inferred": True,
                    "source_split": "train",
                }
            )
    rng.shuffle(pool)
    return pool


def test_group_key_reads_patient_index_from_filenames():
    assert group_key_for_filename("person100_bacteria_475.jpeg") == ("p100", True)
    assert group_key_for_filename("person9_virus_41.jpeg") == ("p9", True)
    assert group_key_for_filename("IM-0115-0001.jpeg") == ("n0115", True)
    assert group_key_for_filename("NORMAL2-IM-1427-0001.jpeg") == ("n1427", True)
    key, inferred = group_key_for_filename("scan_0001.jpeg")
    assert inferred is False and key.startswith("f:")


def test_group_key_namespaces_the_two_numbering_schemes():
    pneumonia, _ = group_key_for_filename("person115_bacteria_1.jpeg")
    normal, _ = group_key_for_filename("IM-0115-0001.jpeg")
    assert pneumonia != normal


def test_split_is_deterministic_for_a_fixed_seed():
    pool = make_pool()
    first = build_split(pool, seed=7)
    second = build_split(list(reversed(pool)), seed=7)
    for name in SPLIT_NAMES:
        assert [record["path"] for record in first[name]] == [record["path"] for record in second[name]]


def test_split_changes_with_the_seed():
    pool = make_pool()
    first = {record["path"] for record in build_split(pool, seed=1)["test"]}
    second = {record["path"] for record in build_split(pool, seed=2)["test"]}
    assert first != second


def test_no_patient_group_appears_in_two_splits():
    pool = make_pool()
    splits = build_split(pool, seed=42)
    seen = {}
    for name in SPLIT_NAMES:
        for record in splits[name]:
            assert seen.setdefault(record["group"], name) == name


def test_every_image_lands_in_exactly_one_split():
    pool = make_pool()
    splits = build_split(pool, seed=42)
    assigned = [record["path"] for name in SPLIT_NAMES for record in splits[name]]
    assert len(assigned) == len(set(assigned)) == len(pool)


@pytest.mark.parametrize("ratios", [(0.70, 0.15, 0.15), (0.60, 0.20, 0.20)])
def test_split_respects_the_requested_ratios(ratios):
    pool = make_pool()
    summary = summarize(build_split(pool, ratios=ratios, seed=42))
    total = sum(summary[name]["images"] for name in SPLIT_NAMES)
    for name, ratio in zip(SPLIT_NAMES, ratios):
        assert abs(summary[name]["images"] / total - ratio) < 0.05


def test_split_is_stratified_by_class():
    pool = make_pool(n_normal=300, n_pneumonia=700, groups_per_class=(150, 200))
    summary = summarize(build_split(pool, seed=42))
    for name in SPLIT_NAMES:
        per_class = summary[name]["per_class"]
        share = per_class["PNEUMONIA"] / (per_class["PNEUMONIA"] + per_class["NORMAL"])
        assert abs(share - 0.7) < 0.06, (name, per_class)


def test_single_class_pool_still_splits():
    pool = make_pool(n_normal=0, n_pneumonia=100, groups_per_class=(0, 40))
    summary = summarize(build_split(pool, seed=3))
    assert summary["train"]["images"] > 0 and summary["test"]["images"] > 0
    assert summary["test"]["per_class"]["NORMAL"] == 0


def test_invalid_ratios_are_rejected():
    pool = make_pool()
    with pytest.raises(ValueError):
        build_split(pool, ratios=(0.5, 0.2, 0.2))


def test_save_and_load_round_trip(tmp_path):
    pool = make_pool()
    splits = build_split(pool, seed=42)
    path = tmp_path / "splits.json"
    save_split(str(path), splits, seed=42, ratios=(0.7, 0.15, 0.15), data_root="data/input/chest_xray")
    loaded = load_split(str(path))
    assert loaded["seed"] == 42
    assert loaded["class_names"] == list(CLASS_NAMES)
    assert loaded["summary"]["train"]["images"] == len(splits["train"])
    assert loaded["splits"]["test"][0]["path"] == splits["test"][0]["path"]


def test_collect_pool_ignores_system_files(tmp_path):
    for split in SPLIT_NAMES:
        for label in CLASS_NAMES:
            (tmp_path / split / label).mkdir(parents=True)
    (tmp_path / "train" / "NORMAL" / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "train" / "NORMAL" / "IM-0001-0001.jpeg").write_bytes(b"x")
    (tmp_path / "test" / "PNEUMONIA" / "person5_bacteria_1.jpeg").write_bytes(b"x")
    pool = collect_pool(str(tmp_path))
    assert len(pool) == 2
    groups = {record["group"] for record in pool}
    assert groups == {"n0001", "p5"}
