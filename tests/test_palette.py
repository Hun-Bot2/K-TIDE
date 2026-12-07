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


def test_assignment_model_label_and_color():
    from ktide.palette import TABLEAU, color, data_label, known_labels, model_label

    label = model_label("A1", data_label("colab-t4-asg-v1.2-abc"), "optimization")
    assert label == "A1 · asg-v1.2"
    assert label in known_labels()
    assert color(label) == TABLEAU["A1"][0]


def test_hf_end_keys_move_into_train_section():
    from ktide.train.sft import end_of_training

    out = end_of_training({"train_runtime": 3.0, "train_loss": 1.5, "total_flos": None})
    assert out == {"train/runtime_s": 3.0, "train/mean_loss": 1.5}


def test_two_stage_models_have_labels_and_colors():
    from ktide.palette import TABLEAU, color, data_label, known_labels, model_label

    for condition in ("A2", "A3"):
        label = model_label(condition, data_label("gpu-pool-v1+asg-v1.2-abc"), "optimization")
        assert label == f"{condition} · pool-v1" and label in known_labels()
        assert color(label) == TABLEAU[condition][0]


def test_run_name_shows_method_and_stage():
    from types import SimpleNamespace

    from ktide.train.sft import run_name

    args = SimpleNamespace(method="full", stage="stage 1", condition="A2", data_label="pool-v1")
    assert run_name(args) == "A2 · full FT stage 1 training (pool-v1)"
