from ktide.evalset.judge_probe import compare, per_item
from ktide.evalset.term_swap import unchanged_ratio


def test_per_item_means_over_passes_and_paired_compare():
    p1 = {"a": {"verdict": "correct"}, "b": {"verdict": "incorrect"}}
    p2 = {"a": {"verdict": "partial"}, "b": {"verdict": "incorrect"}}
    assert per_item([p1, p2], "ref", "score") == {"a": 0.75, "b": 0.0}
    c = compare({"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0})
    assert c["n"] == 2 and c["diff"] == 0.5 and (c["better"], c["same"], c["worse"]) == (1, 1, 0)


def test_unchanged_ratio_ignores_term_tokens():
    before, after = "LoRA는 저차원 행렬을 학습한다.", "로라는 저차원 행렬을 학습한다."
    assert unchanged_ratio(before, after, ["LoRA"]) == 1.0
    assert unchanged_ratio("A B C D", "A X C D", []) == 0.75
