from evaluate import parse_checkpoint


def test_parse_checkpoint_splits_label_and_path():
    assert parse_checkpoint("mobilenet=docs/results/densitynet_mobilenet_part_A.pt") == (
        "mobilenet",
        "docs/results/densitynet_mobilenet_part_A.pt",
    )


def test_parse_checkpoint_defaults_the_label_to_the_file_stem():
    assert parse_checkpoint("docs/results/densitynet_part_A.pt") == (
        "densitynet_part_A",
        "docs/results/densitynet_part_A.pt",
    )
