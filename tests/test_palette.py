from ktide.palette import color, data_label, known_labels, model_label


def test_model_label_shared_by_training_and_evaluation():
    assert data_label("20261126-143653_cb5f0b4_gpu-data-v1-zdcaw8el") == "data-v1"
    assert model_label("M2", "data-v1", "controlled") == "M2 · data-v1"
    assert model_label("M1", "data-v1", "pilot") == "M1 · data-v1 · BF16 pilot"
    assert model_label("M0", None, "baseline") == "M0 · base model"
    assert model_label("B0", "data-v1", None) is None


def test_colors_follow_condition_and_version():
    assert color("M1 · data-v1") == "#1f77b4"
    assert color("M1 · data-v2") == "#aec7e8"
    assert color("M1 · data-v1 · BF16 pilot") == "#aec7e8"
    assert color("M4 · data-v1") == "#17becf"
    labels = known_labels()
    assert len(labels) == len(set(labels)) and "M3 · data-v3" in labels
