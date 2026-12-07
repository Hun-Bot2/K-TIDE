from ktide.evalset.uncertainty import paired, summarize


def test_summarize_reports_judge_variation_and_ci():
    passes = [{"a": 4, "b": 2, "c": 3}, {"a": 4, "b": 3, "c": 3}]
    s = summarize(passes, b=500)
    assert s["n_items"] == 3 and s["n_passes"] == 2
    assert s["pass_means"] == [3.0, 3.3333] and s["judge_sd"] > 0
    assert s["item_agreement"] == round(2 / 3, 4)
    assert s["ci95"][0] <= s["mean"] <= s["ci95"][1]


def test_single_pass_ci_covers_items_only():
    s = summarize([{"a": 1.0, "b": 0.0}], b=200)
    assert s["judge_sd"] is None and s["ci_covers"].startswith("items only")


def test_paired_difference_on_shared_items():
    a = [{"x": 1.0, "y": 0.0, "z": 0.0}]
    b = [{"x": 1.0, "y": 1.0}]
    p = paired(a, b, b=200)
    assert p["n_items"] == 2 and p["diff"] == 0.5 and p["better_same_worse"] == [1, 1, 0]
