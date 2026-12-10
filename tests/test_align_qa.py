from ktide.train_data.align_qa import form_problems, is_yes_no, korean_names, term_problems
from ktide.train_data.coverage_qa import answer_has_value, eval_check


def test_yes_no_detection():
    assert is_yes_no("불용어 제거가 항상 좋은가?")
    assert is_yes_no("Weight Tying은 어떤 두 층 사이에서든 적용할 수 있는가?") is False
    assert is_yes_no("토큰화란 무엇인가?") is False
    assert is_yes_no("검증 데이터를 학습에 넣으면 어떤 문제가 생기는가?") is False


def test_form_problems():
    assert form_problems("불용어 제거가 항상 좋은가?", "아니다. 과제에 따라 다르다.") == []
    assert form_problems("불용어 제거가 항상 좋은가?", "과제에 따라 다르다.")
    assert form_problems("토큰화란 무엇인가?", "텍스트를 토큰으로 나누기 위해서다.")
    assert form_problems("토큰화란 무엇인가?", "텍스트를 토큰으로 나누는 과정이다.") == []
    assert form_problems("Softmax를 쓰는 이유는 무엇인가?", "확률로 바꾸기 때문이다.") == []
    assert form_problems("IDF의 목적은 무엇인가?", "흔한 단어를 낮추기 위해서다.") == []
    assert form_problems("SFT는 무엇인가?", "응답을 학습하기 위해서다.")


def test_term_problems():
    concepts = {"sft": {"canonical_term": "SFT", "ko_name": "지도 미세조정"}}
    names = korean_names(["sft"], concepts)
    assert term_problems("지도 미세조정은 응답을 학습한다.", names)
    assert term_problems("SFT는 응답을 학습한다.", names) == []


def test_eval_check_is_restricted():
    assert abs(eval_check("2/3") - 2 / 3) < 1e-12
    assert abs(eval_check("-log(0.25)") - 1.3862943611) < 1e-9
    assert eval_check('__import__("os")') is None
    assert eval_check("") is None


def test_answer_has_value():
    assert answer_has_value("0.67이다. 2를 3으로 나눈 값이다.", 2 / 3)
    assert answer_has_value("32GB이다.", 32.0)
    assert not answer_has_value("0.5이다.", 2 / 3)


def test_answer_check_allows_plain_negation():
    from ktide.train_data.augment_qa import Checker

    chk = Checker([], [], [])
    assert chk.answer("아니다. 순서를 바꾸면 값이 달라지므로 대칭 거리가 아니다.") == []
    assert chk.answer("토큰을 나누는 과정입니다.")
    assert chk.answer("토큰을 나누는 과정이에요.")
