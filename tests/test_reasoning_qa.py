import re

from ktide.train_data.reasoning_calc import GENERATORS, rows
from ktide.train_data.reasoning_qa import NO, YES, rule_problems

NAMES = {"self_attention": {"canonical_term": "Self-Attention", "ko_name": "셀프 어텐션"}}


def test_calc_rows_format():
    out = rows(12, 17)
    assert len(out) >= 160  # about 5% of the new rows
    assert {g for g, *_ in out} == {g.__name__ for g in GENERATORS}
    for _, _, q, a in out:
        assert a.endswith("다."), a
        assert len(a.split()) <= 35, a
        assert rule_problems(q, a, [], {}, "calc") == [], (q, a)


def test_calc_result_comes_after_the_work():
    for g, _, q, a in rows(12, 17):
        if g == "c_precision":
            tp, fp = map(int, re.findall(r"\d+", q)[:2])
            assert a.index("=") < a.rindex(f"{tp / (tp + fp):.2f}"[:3])
        if g == "c_f1":
            p, r = (float(x) for x in re.findall(r"\d\.\d+", q)[:2])
            want = 2 * p * r / (p + r)
            assert f"{want:.2f}" in a or f"{want:g}" in a, (q, a)


def test_rule_problems():
    ok = ("Self-Attention은 같은 시퀀스 안에서 Query와 Key의 관련도로 Value를 가중합해 "
          "각 위치가 다른 위치의 정보를 모으게 한다.")
    assert rule_problems("왜 필요한가?", ok, ["self_attention"], NAMES, "reason") == []
    assert rule_problems("왜 필요한가", ok, [], NAMES, "reason")  # no question mark
    assert rule_problems("왜 필요한가?", "강의에서 보듯 " + ok, [], NAMES, "reason")
    ko = ok.replace("Self-Attention", "셀프 어텐션")
    assert rule_problems("왜 필요한가?", ko, ["self_attention"], NAMES, "reason")
    assert rule_problems("왜 필요한가?", " ".join(["단어"] * 36) + "다.", [], NAMES, "reason")
    # yes/no question must start with the verdict
    assert rule_problems("맞는가?", "Self-Attention은 위치를 구분한다.", [], NAMES, "judge")


def test_verdict_patterns():
    assert YES.match("그렇다. 이유는") and not NO.match("그렇다.")
    assert NO.match("아니다. 이유는") and not YES.match("아니다.")
