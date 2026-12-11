import random
import re

import pytest

from ktide.train_data.augment_qa import Checker
from ktide.train_data.judgment_calc_qa import (
    GENERATORS,
    da,
    fix_particle,
    g_f1,
    g_precision,
    korean_variant,
    obj,
    ro,
    wa,
)


def test_particles_follow_spoken_number():
    assert da("0.75") == "0.75다"  # 오
    assert da("0.6") == "0.6이다"  # 육
    assert da("16/4") == "16/4다"
    assert obj("1") == "1을" and obj("0.44") == "0.44를"
    assert wa("(1, 2, 0)") == "(1, 2, 0)과" and wa("0.25") == "0.25와"
    assert ro("3") == "3으로" and ro("1") == "1로" and ro("8") == "8로" and ro("4") == "4로"
    assert ro("e^0)") == "e^0)으로"


def test_korean_variant_fixes_particle():
    m = {"canonical_term": "Dot Product", "ko_name": "내적"}
    assert korean_variant("Dot Product는 길이와 무관한가?", m) == "내적은 길이와 무관한가?"
    m = {"canonical_term": "BERT", "ko_name": "BERT"}
    assert korean_variant("BERT는 Encoder인가?", m) is None
    assert fix_particle("모델이 크다", "모델") == "모델이 크다"


@pytest.mark.parametrize("gen", GENERATORS, ids=lambda g: g.__name__)
def test_generators_pass_answer_checks(gen):
    chk = Checker([], [], [])
    rng = random.Random(1)
    for _ in range(8):
        _, q, a = gen(rng)
        assert q and a
        assert len(a.split()) <= 40, a
        assert chk.answer(a) == [], (a, chk.answer(a))


def test_arithmetic_is_recomputable_from_question():
    rng = random.Random(2)
    for _ in range(10):
        _, q, a = g_precision(rng)
        tp, fp = map(int, re.search(r"TP (\d+), FP (\d+)", q).groups())
        assert a.startswith(f"{tp / (tp + fp):.2f}")
        _, q, a = g_f1(rng)
        p, r = map(float, re.search(r"Precision이 ([\d.]+), Recall이 ([\d.]+)", q).groups())
        assert a.startswith(f"{2 * p * r / (p + r):.2f}")
